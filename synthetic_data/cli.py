# synthetic_data/cli.py
"""Command-line interface for synthetic data generation and confounder extraction."""

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import SyntheticDataConfig, LLMConfig, StructuredDataConfig, DEFAULT_CLINICAL_QUESTION
from .dgp_terms import NONLINEARITIES
from .generator import generate_synthetic_dataset
from .llm_client import parse_json_response

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Confounder extraction helpers
# ---------------------------------------------------------------------------

def truncate_to_last_n_tokens(text: str, tokenizer, max_tokens: int) -> str:
    """Truncate text to the last N tokens using the model's tokenizer."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    truncated_ids = token_ids[-max_tokens:]
    return tokenizer.decode(truncated_ids, skip_special_tokens=True)


def build_extraction_prompt(clinical_text: str, confounders: List[Dict[str, Any]]) -> str:
    """Build a dynamic extraction prompt based on confounder definitions."""
    instructions = []
    json_fields = []

    for i, conf in enumerate(confounders, 1):
        name = conf["name"]
        conf_type = conf["type"]
        description = conf.get("description", name.replace("_", " ").title())

        if conf_type == "categorical":
            categories = conf.get("categories", [])
            cat_list = ", ".join(f'"{c}"' for c in categories)
            instructions.append(
                f'{i}. {name} (categorical): {description}\n'
                f'   Valid values: {cat_list}'
            )
            json_fields.append(f'"{name}": "<category>"')
        else:  # continuous
            instructions.append(
                f'{i}. {name} (continuous): {description}\n'
                f'   Respond with a numeric value.'
            )
            json_fields.append(f'"{name}": <number>')

    instructions_text = "\n".join(instructions)
    json_example = "{" + ", ".join(json_fields) + "}"

    prompt = f"""Read this clinical note and extract the following patient characteristics:

{instructions_text}

Clinical Note:
{clinical_text}

Respond with JSON only, no other text:
{json_example}"""

    return prompt


def parse_harmony_response(text: str) -> str:
    """Parse harmony format response to extract the final channel content."""
    if not text:
        return text

    final_match = re.search(r'<\|channel\|>final[^<]*<\|message\|>(.+?)(?:<\||$)', text, re.DOTALL)
    if final_match:
        return final_match.group(1).strip()

    message_match = re.search(r'<\|message\|>(.+?)(?:<\||$)', text, re.DOTALL)
    if message_match:
        return message_match.group(1).strip()

    return text


def strip_reasoning_prefix(text: str, marker: Optional[str] = None) -> str:
    """Strip reasoning prefix from model output."""
    if not text:
        return text

    if '<|channel|>' in text or '<|message|>' in text:
        return parse_harmony_response(text)

    if not marker:
        return text

    marker_lower = marker.lower()
    text_lower = text.lower()

    idx = text_lower.find(marker_lower)
    if idx != -1:
        return text[idx + len(marker):].strip()

    return text


def parse_extraction_response(
    response: str,
    confounders: List[Dict[str, Any]],
    reasoning_marker: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse the LLM JSON response to extract all confounder values."""
    response = strip_reasoning_prefix(response, reasoning_marker)
    response = response.strip()

    try:
        parsed = parse_json_response(response, expect_type=dict)
    except ValueError:
        logger.warning(f"Could not parse JSON response: {response[:200]}")
        result = {}
        for conf in confounders:
            name = conf["name"]
            if conf["type"] == "categorical":
                result[name] = "unknown"
            else:
                result[name] = None
        return result

    result = {}
    for conf in confounders:
        name = conf["name"]
        conf_type = conf["type"]
        value = parsed.get(name)

        if conf_type == "categorical":
            categories = conf.get("categories", [])
            if value is None:
                result[name] = "unknown"
            elif str(value) in categories:
                result[name] = str(value)
            else:
                value_lower = str(value).lower()
                matched = False
                for cat in categories:
                    if cat.lower() == value_lower:
                        result[name] = cat
                        matched = True
                        break
                if not matched:
                    logger.debug(f"Invalid category '{value}' for {name}, valid: {categories}")
                    result[name] = "unknown"
        else:  # continuous
            if value is None:
                result[name] = None
            else:
                try:
                    result[name] = float(value)
                except (ValueError, TypeError):
                    logger.debug(f"Could not parse continuous value '{value}' for {name}")
                    result[name] = None

    return result


def parse_ground_truth_from_patient_prompt(
    patient_prompt: str,
    confounders: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Parse ground truth values from the patient_prompt column."""
    result = {}

    for conf in confounders:
        name = conf["name"]
        conf_type = conf["type"]
        description = conf.get("description", name.replace("_", " ").title())

        pattern = rf'-\s*{re.escape(description)}:\s*'

        for line in patient_prompt.split('\n'):
            if re.search(pattern, line, re.IGNORECASE):
                match = re.search(pattern + r'(.+?)(?:\s*\(|$)', line, re.IGNORECASE)
                if match:
                    value_str = match.group(1).strip()

                    if conf_type == "continuous":
                        num_match = re.search(r'([\d.]+)', value_str)
                        if num_match:
                            try:
                                result[name] = float(num_match.group(1))
                            except ValueError:
                                result[name] = None
                        else:
                            result[name] = None
                    else:  # categorical
                        quoted_match = re.search(r'"([^"]+)"', value_str)
                        if quoted_match:
                            result[name] = quoted_match.group(1)
                        else:
                            result[name] = value_str.strip()
                    break

        if name not in result:
            if conf_type == "categorical":
                result[name] = "unknown"
            else:
                result[name] = None

    return result


def _make_empty_result(confounders: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return unknown/None for all confounders."""
    result = {}
    for conf in confounders:
        if conf["type"] == "categorical":
            result[conf["name"]] = "unknown"
        else:
            result[conf["name"]] = None
    return result


class _OpenAIExtractionClient:
    """Client for OpenAI-compatible API (including vLLM server)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        confounders: Optional[List[Dict[str, Any]]] = None,
        max_text_tokens: int = 100000,
        reasoning_marker: Optional[str] = None,
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        from transformers import AutoTokenizer
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.confounders = confounders or []
        self.max_text_tokens = max_text_tokens
        self.reasoning_marker = reasoning_marker
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        logger.info(f"Initialized OpenAI client: {base_url} / {model}")

    def extract_batch(
        self,
        clinical_texts: List[str],
        batch_size: int = 10,
        temperature: float = 0.0,
        max_tokens: int = 5000,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        results = []
        raw_responses = []

        for i in tqdm(range(0, len(clinical_texts), batch_size), desc="Extracting"):
            batch = clinical_texts[i:i + batch_size]

            for text in batch:
                truncated = truncate_to_last_n_tokens(text, self.tokenizer, self.max_text_tokens)
                prompt = build_extraction_prompt(truncated, self.confounders)

                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    msg = response.choices[0].message
                    content = msg.content

                    if content is None:
                        if hasattr(msg, 'reasoning_content') and msg.reasoning_content:
                            content = msg.reasoning_content
                        elif hasattr(msg, 'model_extra') and msg.model_extra:
                            extra = msg.model_extra
                            if 'reasoning_content' in extra:
                                content = extra['reasoning_content']
                            elif 'reasoning' in extra:
                                content = extra['reasoning']
                        elif hasattr(msg, '__dict__'):
                            for key in ['reasoning_content', 'reasoning', 'text']:
                                if key in msg.__dict__ and msg.__dict__[key]:
                                    content = msg.__dict__[key]
                                    break

                    if content is None:
                        logger.warning(f"LLM returned None content. Message fields: {dir(msg)}")
                        try:
                            msg_dict = msg.model_dump() if hasattr(msg, 'model_dump') else dict(msg)
                            logger.warning(f"Message dict: {msg_dict}")
                        except Exception:
                            pass
                        results.append(_make_empty_result(self.confounders))
                        raw_responses.append("<None>")
                        continue

                    raw_response = content.strip()
                    raw_responses.append(raw_response)
                    extracted = parse_extraction_response(
                        raw_response, self.confounders, self.reasoning_marker
                    )
                    results.append(extracted)
                except Exception as e:
                    logger.error(f"Error extracting from text: {e}")
                    results.append(_make_empty_result(self.confounders))
                    raw_responses.append(f"<Error: {e}>")

        return results, raw_responses


def evaluate_extraction_accuracy(
    df: pd.DataFrame,
    confounders: List[Dict[str, Any]],
    extracted_prefix: str = "llm_extracted_",
    true_prefix: str = "true_",
) -> Dict[str, Any]:
    """Evaluate extraction accuracy against ground truth for all confounders."""
    metrics: Dict[str, Any] = {
        "per_confounder": {},
        "aggregate": {},
    }

    total_categorical_correct = 0
    total_categorical_valid = 0
    all_continuous_correlations = []

    for conf in confounders:
        name = conf["name"]
        conf_type = conf["type"]
        extracted_col = f"{extracted_prefix}{name}"
        true_col = f"{true_prefix}{name}"

        if extracted_col not in df.columns:
            logger.warning(f"Extracted column '{extracted_col}' not found")
            continue
        if true_col not in df.columns:
            logger.warning(f"True column '{true_col}' not found")
            continue

        if conf_type == "categorical":
            valid_mask = df[extracted_col] != "unknown"
            valid_df = df[valid_mask]

            total = len(df)
            total_valid = len(valid_df)
            unknown_count = (~valid_mask).sum()

            if total_valid > 0:
                correct = (valid_df[extracted_col].astype(str) == valid_df[true_col].astype(str)).sum()
                accuracy = correct / total_valid
                total_categorical_correct += correct
                total_categorical_valid += total_valid
            else:
                accuracy = 0.0

            coverage = total_valid / total if total > 0 else 0.0

            categories = conf.get("categories", [])
            per_category = {}
            for cat in categories:
                cat_mask = valid_df[true_col].astype(str) == str(cat)
                if cat_mask.sum() > 0:
                    cat_correct = (valid_df.loc[cat_mask, extracted_col].astype(str) == str(cat)).sum()
                    per_category[cat] = cat_correct / cat_mask.sum()

            metrics["per_confounder"][name] = {
                "type": "categorical",
                "accuracy": accuracy,
                "coverage": coverage,
                "total_samples": total,
                "valid_extractions": total_valid,
                "unknown_extractions": unknown_count,
                "per_category_accuracy": per_category,
            }

        else:  # continuous
            valid_mask = df[extracted_col].notna() & df[true_col].notna()
            valid_df = df[valid_mask]

            total = len(df)
            total_valid = len(valid_df)
            missing_count = (~valid_mask).sum()

            if total_valid > 1:
                extracted_vals = valid_df[extracted_col].astype(float)
                true_vals = valid_df[true_col].astype(float)

                correlation = np.corrcoef(extracted_vals, true_vals)[0, 1]
                if not np.isnan(correlation):
                    all_continuous_correlations.append(correlation)

                mae = np.abs(extracted_vals - true_vals).mean()
                rmse = np.sqrt(((extracted_vals - true_vals) ** 2).mean())
            else:
                correlation = None
                mae = None
                rmse = None

            coverage = total_valid / total if total > 0 else 0.0

            metrics["per_confounder"][name] = {
                "type": "continuous",
                "correlation": correlation,
                "mae": mae,
                "rmse": rmse,
                "coverage": coverage,
                "total_samples": total,
                "valid_extractions": total_valid,
                "missing_extractions": missing_count,
            }

    if total_categorical_valid > 0:
        metrics["aggregate"]["categorical_accuracy"] = total_categorical_correct / total_categorical_valid
        metrics["aggregate"]["total_categorical_samples"] = total_categorical_valid
    else:
        metrics["aggregate"]["categorical_accuracy"] = None
        metrics["aggregate"]["total_categorical_samples"] = 0

    if all_continuous_correlations:
        metrics["aggregate"]["mean_continuous_correlation"] = np.mean(all_continuous_correlations)
        metrics["aggregate"]["num_continuous_confounders"] = len(all_continuous_correlations)
    else:
        metrics["aggregate"]["mean_continuous_correlation"] = None
        metrics["aggregate"]["num_continuous_confounders"] = 0

    return metrics


def _convert_numpy(obj):
    """Convert numpy values to Python types for JSON serialization."""
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy(v) for v in obj]
    return obj


def run_confounder_extraction(
    df: pd.DataFrame,
    confounders: List[Dict[str, Any]],
    output_dir: str,
    model_name: str = "openai/gpt-oss-120b",
    api_url: str = "http://localhost:8000/v1",
    api_key: str = "EMPTY",
    batch_size: int = 10,
    max_text_tokens: int = 100000,
    max_completion_tokens: int = 5000,
    reasoning_marker: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Run confounder extraction and evaluation on a generated dataset.

    Args:
        df: DataFrame with 'clinical_text' and optionally 'patient_prompt' columns
        confounders: List of confounder definitions from metadata
        output_dir: Directory to save extraction outputs
        model_name: Model name/path
        api_url: OpenAI-compatible API URL
        api_key: API key
        batch_size: Batch size for extraction
        max_text_tokens: Max tokens to keep from end of each clinical text
        max_completion_tokens: Max tokens for model response
        reasoning_marker: Optional marker to strip legacy reasoning prefix

    Returns:
        Tuple of (augmented DataFrame, metrics dict or None)
    """
    logger.info(f"Extracting {len(confounders)} confounders:")
    for conf in confounders:
        if conf["type"] == "categorical":
            logger.info(f"  - {conf['name']} (categorical): {conf.get('categories', [])}")
        else:
            logger.info(f"  - {conf['name']} (continuous)")

    # Initialize extraction client
    client = _OpenAIExtractionClient(
        base_url=api_url,
        model=model_name,
        api_key=api_key,
        confounders=confounders,
        max_text_tokens=max_text_tokens,
        reasoning_marker=reasoning_marker,
    )

    # Extract confounders
    clinical_texts = df["clinical_text"].tolist()
    extracted_values_list, raw_responses = client.extract_batch(
        clinical_texts,
        batch_size=batch_size,
        max_tokens=max_completion_tokens,
    )

    # Add extracted values to dataframe
    for conf in confounders:
        name = conf["name"]
        df[f"llm_extracted_{name}"] = [ev.get(name) for ev in extracted_values_list]

    df["llm_raw_response"] = raw_responses

    # Log extraction statistics
    logger.info("\nExtraction Statistics:")
    for conf in confounders:
        name = conf["name"]
        col_name = f"llm_extracted_{name}"
        logger.info(f"\n  {name}:")

        if conf["type"] == "categorical":
            value_counts = df[col_name].value_counts()
            for val, count in value_counts.items():
                logger.info(f"    {val}: {count} ({count/len(df)*100:.1f}%)")
        else:
            valid_mask = df[col_name].notna()
            valid_count = valid_mask.sum()
            if valid_count > 0:
                values = df.loc[valid_mask, col_name].astype(float)
                logger.info(f"    Valid: {valid_count} ({valid_count/len(df)*100:.1f}%)")
                logger.info(f"    Mean: {values.mean():.2f}, Std: {values.std():.2f}")
                logger.info(f"    Min: {values.min():.2f}, Max: {values.max():.2f}")
            else:
                logger.info("    No valid extractions")

    # Parse ground truth and evaluate accuracy
    metrics = None
    if "patient_prompt" in df.columns:
        logger.info("\nParsing ground truth from 'patient_prompt' column...")

        ground_truth_list = []
        for patient_prompt in tqdm(df["patient_prompt"], desc="Parsing ground truth"):
            gt = parse_ground_truth_from_patient_prompt(patient_prompt, confounders)
            ground_truth_list.append(gt)

        for conf in confounders:
            name = conf["name"]
            df[f"true_{name}"] = [gt.get(name) for gt in ground_truth_list]

        metrics = evaluate_extraction_accuracy(df, confounders)

        logger.info("\n" + "=" * 60)
        logger.info("EXTRACTION ACCURACY METRICS")
        logger.info("=" * 60)

        for name, conf_metrics in metrics["per_confounder"].items():
            logger.info(f"\n{name} ({conf_metrics['type']}):")
            if conf_metrics["type"] == "categorical":
                logger.info(f"  Accuracy: {conf_metrics['accuracy']:.4f}")
                logger.info(f"  Coverage: {conf_metrics['coverage']:.4f}")
                logger.info(f"  Valid/Unknown: {conf_metrics['valid_extractions']}/{conf_metrics['unknown_extractions']}")
                if conf_metrics.get("per_category_accuracy"):
                    logger.info("  Per-category accuracy:")
                    for cat, acc in conf_metrics["per_category_accuracy"].items():
                        logger.info(f"    {cat}: {acc:.4f}")
            else:
                if conf_metrics["correlation"] is not None:
                    logger.info(f"  Correlation: {conf_metrics['correlation']:.4f}")
                    logger.info(f"  MAE: {conf_metrics['mae']:.4f}")
                    logger.info(f"  RMSE: {conf_metrics['rmse']:.4f}")
                logger.info(f"  Coverage: {conf_metrics['coverage']:.4f}")
                logger.info(f"  Valid/Missing: {conf_metrics['valid_extractions']}/{conf_metrics['missing_extractions']}")

        agg = metrics["aggregate"]
        logger.info(f"\n{'=' * 60}")
        logger.info("AGGREGATE METRICS:")
        if agg.get("categorical_accuracy") is not None:
            logger.info(f"  Categorical accuracy (all): {agg['categorical_accuracy']:.4f}")
            logger.info(f"  Total categorical samples: {agg['total_categorical_samples']}")
        if agg.get("mean_continuous_correlation") is not None:
            logger.info(f"  Mean continuous correlation: {agg['mean_continuous_correlation']:.4f}")
            logger.info(f"  Num continuous confounders: {agg['num_continuous_confounders']}")

        # Save metrics
        metrics_path = Path(output_dir) / "dataset_with_extraction.metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(_convert_numpy(metrics), f, indent=2)
        logger.info(f"\nSaved metrics to: {metrics_path}")
    else:
        logger.info("\nSkipping accuracy evaluation: 'patient_prompt' column not found")

    # Save augmented dataset
    output_path = Path(output_dir) / "dataset_with_extraction.parquet"
    df.to_parquet(output_path, index=False)
    logger.info(f"Saved dataset with extractions to: {output_path}")

    return df, metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _comma_list(value: str) -> List[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return items


def _add_dgp_factor_arguments(parser: argparse.ArgumentParser) -> None:
    """Role, equation-shape, and generation-time factor flags (all default to the config)."""

    roles = parser.add_argument_group("additional roles and equation shape")
    roles.add_argument(
        "--num-instruments", type=int, default=None,
        help="Variables that enter the treatment equation only (default: 0)",
    )
    roles.add_argument(
        "--num-prognostic", type=int, default=None,
        help="Variables that enter the outcome equation only (default: 0)",
    )
    roles.add_argument(
        "--modifier-main-effects", action="store_true", default=None,
        help="Give effect-modifier-only variables an outcome main effect too",
    )
    roles.add_argument(
        "--nonlinearity", choices=list(NONLINEARITIES), default=None,
        help="Shape of continuous outcome main terms and treatment interactions (default: none)",
    )
    roles.add_argument(
        "--dgp-mode",
        choices=["parametric", "interacting", "subgroup", "nonparametric", "composite"],
        default=None,
        help="Equation complexity mode: parametric (default), interacting, subgroup, nonparametric, or composite",
    )
    roles.add_argument(
        "--max-treatment-interactions", type=int, default=None,
        help="Optional cap on pairwise confounder interactions in the treatment equation",
    )
    roles.add_argument(
        "--treatment-logit-std", type=float, default=None,
        help="SD of the treatment linear predictor (default: --target-logit-std)",
    )
    roles.add_argument(
        "--outcome-logit-std", type=float, default=None,
        help="SD of the outcome linear predictor (default: --target-logit-std)",
    )
    roles.add_argument(
        "--modifier-strength", type=float, default=None,
        help="Multiplier for the treatment x effect-modifier coefficients (default: 2.0)",
    )

    factors = parser.add_argument_group("generation-time factors")
    factors.add_argument(
        "--covariate-correlation", type=float, default=None,
        help="Exchangeable latent correlation of a Gaussian copula over the variables (default: 0)",
    )
    factors.add_argument(
        "--documentation-rate", type=float, default=None,
        help="Probability that each variable's value is given to the note writer (default: 1.0)",
    )
    factors.add_argument(
        "--documentation-mechanism", choices=["mcar", "mnar"], default=None,
        help="mcar: constant probability; mnar: logistic in the standardized value (default: mcar)",
    )
    factors.add_argument(
        "--documentation-mnar-slope", type=float, default=None,
        help="Logistic slope of the MNAR documentation probability (default: 1.0)",
    )
    factors.add_argument(
        "--documented-variables", type=_comma_list, default=None,
        help="Comma-separated variables under documentation control (default: all)",
    )
    factors.add_argument(
        "--post-treatment-rate", type=float, default=None,
        help="Enable post-treatment dated notes: probability that a patient has them",
    )
    factors.add_argument(
        "--post-treatment-events", type=_comma_list, default=None,
        help="Comma-separated post-treatment events (default: toxicity,early_response)",
    )
    factors.add_argument(
        "--post-treatment-regimen-mention-prob", type=float, default=None,
        help="Probability that a post-treatment note names the regimen (default: 0.5)",
    )
    factors.add_argument(
        "--num-proxy-variables", type=int, default=None,
        help="Confounders that get a near-duplicate proxy variable (default: 0)",
    )
    factors.add_argument(
        "--proxy-correlation", type=float, default=None,
        help="Latent correlation of each proxy with its confounder (default: 0.9)",
    )


_FACTOR_ARGUMENTS = (
    "num_instruments",
    "num_prognostic",
    "modifier_main_effects",
    "nonlinearity",
    "dgp_mode",
    "max_treatment_interactions",
    "treatment_logit_std",
    "outcome_logit_std",
    "modifier_strength",
    "covariate_correlation",
    "documentation_rate",
    "documentation_mechanism",
    "documentation_mnar_slope",
    "num_proxy_variables",
    "proxy_correlation",
)


def _apply_dgp_factor_arguments(config: SyntheticDataConfig, args: argparse.Namespace) -> None:
    """Set every factor flag that was given; the others keep the config's value."""

    for name in _FACTOR_ARGUMENTS:
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    if args.documented_variables is not None:
        config.documented_variables_subset = list(args.documented_variables)
    post = {
        key: value
        for key, value in (
            ("rate", args.post_treatment_rate),
            ("events", args.post_treatment_events),
            ("regimen_mention_prob", args.post_treatment_regimen_mention_prob),
        )
        if value is not None
    }
    if post:
        config.post_treatment_notes = {**(config.post_treatment_notes or {}), **post}


def main(argv: Optional[List[str]] = None):
    """Main entry point for CLI.

    Dispatch the longitudinal simulator and re-equation commands, or run the
    existing LLM-based generator.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "design-bank":
        from .study_designs import designs_main
        return designs_main(argv[1:])
    if argv and argv[0] == "paraphrase-bank":
        from .paraphrase_bank import paraphrase_bank_main
        return paraphrase_bank_main(argv[1:])
    if argv and argv[0] == "longitudinal":
        from .longitudinal import longitudinal_main
        return longitudinal_main(argv[1:])
    if argv and argv[0] == "reequation":
        from .reequation import reequation_main
        return reequation_main(argv[1:])
    if argv and argv[0] == "wide-corpus":
        from .wide_corpus import wide_corpus_main
        return wide_corpus_main(argv[1:])
    if argv and argv[0] == "rich-records":
        from .rich_records.cli import rich_records_main
        return rich_records_main(argv[1:])

    parser = argparse.ArgumentParser(
        description="Generate synthetic clinical datasets with known causal structure using LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Author reusable study designs using an OpenAI-compatible endpoint
  python -m synthetic_data.cli design-bank --output ./design_bank.json --variants-per-question 2

  # Generate pretreatment records and oracle potential outcomes offline
  python -m synthetic_data.cli longitudinal --dataset-size 500 --output-dir ./synthetic_output_longitudinal

  # Generate with local vLLM server
  python -m synthetic_data.cli --api-url http://localhost:8000/v1 --dataset-size 100

  # Generate with OpenAI API
  python -m synthetic_data.cli --api-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY --model gpt-4

  # Load from config file (CLI args override config file values)
  python -m synthetic_data.cli --config my_config.json --dataset-size 1000

  # Custom clinical question with positivity enforcement
  python -m synthetic_data.cli --clinical-question "Compare pembrolizumab with nivolumab for NSCLC" --enforce-positivity

  # More patients from an existing dataset's saved causal process
  python -m synthetic_data.cli --config original/generation_config.json --dgp-metadata original/metadata.json --dataset-size 10000 --output-dir ./expanded_cohort

  # Generate and extract features in one step
  python -m synthetic_data.cli --dataset-size 100 --extract-features

  # Re-equation: new treatment and outcome equations over an existing cohort's text
  python -m synthetic_data.cli reequation --source original --scenario scenario.json --seed 1 --output-dir ./reequated
        """,
    )

    # Config file (loaded first, then CLI args override)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config file. CLI arguments override config file values.",
    )

    # Clinical question
    parser.add_argument(
        "--clinical-question",
        type=str,
        default=DEFAULT_CLINICAL_QUESTION,
        help="Comparative effectiveness research question",
    )

    # Dataset parameters
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=500,
        help="Number of patients to generate (default: 500)",
    )
    parser.add_argument(
        "--treatment-effect",
        type=float,
        default=None,
        help=(
            "Treatment main-effect coefficient in the outcome equation: log-odds units "
            "for binary outcomes, outcome units for continuous outcomes (not a "
            "probability-scale effect). The realized ATE also depends on the randomly "
            "drawn treatment x effect-modifier interactions; see true_ite in the output. "
            f"Default: {SyntheticDataConfig.treatment_effect_prob}"
        ),
    )
    parser.add_argument(
        "--target-treatment-rate",
        type=float,
        default=0.5,
        help="Target proportion of patients receiving treatment=1 (default: 0.5)",
    )
    parser.add_argument(
        "--target-control-outcome-rate",
        type=float,
        default=None,
        help=(
            "Target outcome rate in control group (treatment=0) "
            f"(default: {SyntheticDataConfig.target_control_outcome_rate})"
        ),
    )
    parser.add_argument(
        "--num-features",
        dest="num_features",
        type=int,
        default=None,
        help="Total number of role-tagged features to generate (default: 8-12, determined by LLM)",
    )
    parser.add_argument(
        "--num-confounders",
        type=int,
        default=None,
        help="Exact number of generated features that should have the confounder role",
    )
    parser.add_argument(
        "--num-effect-modifiers",
        type=int,
        default=None,
        help="Exact number of generated features that should have the effect_modifier role",
    )

    # Positivity enforcement
    parser.add_argument(
        "--enforce-positivity",
        action="store_true",
        help="Enforce minimum treatment/control rates per confounder stratum (avoids positivity violations)",
    )
    parser.add_argument(
        "--min-treatment-rate",
        type=float,
        default=0.1,
        help="Minimum P(T=1|X) per stratum when --enforce-positivity is set (default: 0.1)",
    )
    parser.add_argument(
        "--max-treatment-rate",
        type=float,
        default=0.9,
        help="Maximum P(T=1|X) per stratum when --enforce-positivity is set (default: 0.9)",
    )
    parser.add_argument(
        "--target-logit-std",
        type=float,
        default=2.0,
        help="Target std of logits; lower values compress propensities toward 0.5 (default: 2.0)",
    )

    # Two-stage generation (event timeline, then per-event note expansion)
    parser.add_argument(
        "--min-events",
        type=int,
        default=15,
        help="Minimum events per patient in two-stage mode (default: 15)",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=30,
        help="Maximum events per patient in two-stage mode (default: 30)",
    )
    parser.add_argument(
        "--note-separator",
        type=str,
        default="\n\n<new_note>\n\n",
        help="Separator between concatenated notes in two-stage mode (default: <new_note> tag)",
    )
    parser.add_argument(
        "--drug-perturbation-prob",
        type=float,
        default=0.3,
        help="Probability of generic->brand drug name swapping per note (default: 0.3)",
    )

    # Structured clinical data events
    parser.add_argument(
        "--structured-data",
        action="store_true",
        help="Enable structured clinical data events (encounters, labs, hospitalizations, PROs) in the generated text",
    )
    parser.add_argument(
        "--no-encounters",
        action="store_true",
        help="Disable encounter records (ICD-10/CPT) when --structured-data is enabled",
    )
    parser.add_argument(
        "--no-labs",
        action="store_true",
        help="Disable laboratory results when --structured-data is enabled",
    )
    parser.add_argument(
        "--no-hospitalizations",
        action="store_true",
        help="Disable hospitalization records when --structured-data is enabled",
    )
    parser.add_argument(
        "--no-pros",
        action="store_true",
        help="Disable patient-reported outcomes when --structured-data is enabled",
    )

    # LLM parameters
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000/v1",
        help="OpenAI-compatible API base URL (default: http://localhost:8000/v1 for vLLM)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="API key (can be blank for local models)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openai/gpt-oss-120b",
        help="Model name to use (default: 'openai/gpt-oss-120b')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50000,
        help="Max tokens per LLM response (default: 50000)",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./synthetic_output",
        help="Output directory for generated files (default: ./synthetic_output)",
    )

    # Execution
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Random seed (default: 42). For a given DGP it fixes every patient's sampled "
            "covariates, treatment, and outcome, whatever --num-workers is; the "
            "LLM-designed DGP of a fresh run and all generated text are not seeded"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=40,
        help="Number of parallel API requests for patient generation (default: 40)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--dgp-metadata",
        type=str,
        default=None,
        help="Reuse saved feature definitions, calibrated equations, and distributions from this metadata.json",
    )
    parser.add_argument(
        "--reasoning-marker",
        type=str,
        default=None,
        help="Optional legacy marker to strip reasoning prefix from model output, e.g. 'assistantfinal'.",
    )
    parser.add_argument(
        "--outcome-type",
        type=str,
        choices=["binary", "continuous"],
        default="binary",
        help="Type of outcome: 'binary' (default) or 'continuous'",
    )
    parser.add_argument(
        "--outcome-noise-std",
        type=float,
        default=1.0,
        help="Noise standard deviation for continuous outcomes (default: 1.0)",
    )

    # Explicit feature extraction (post-generation)
    parser.add_argument(
        "--extract-features",
        "--extract-confounders",
        dest="extract_features",
        action="store_true",
        default=False,
        help="After generation, extract explicit features from clinical text using the same LLM and evaluate accuracy",
    )
    parser.add_argument(
        "--no-extract-features",
        dest="extract_features",
        action="store_false",
        help="Skip post-generation explicit feature extraction",
    )
    parser.add_argument(
        "--extraction-max-text-tokens",
        type=int,
        default=100000,
        help="Max tokens to keep from end of each clinical text for extraction (default: 100000)",
    )
    parser.add_argument(
        "--extraction-max-completion-tokens",
        type=int,
        default=5000,
        help="Max tokens for extraction model response (default: 5000)",
    )
    parser.add_argument(
        "--extraction-batch-size",
        type=int,
        default=10,
        help="Batch size for confounder extraction (default: 10)",
    )

    _add_dgp_factor_arguments(parser)

    args = parser.parse_args(argv)

    if args.num_features is None and (
        args.num_confounders is not None or args.num_effect_modifiers is not None
    ):
        args.num_features = (args.num_confounders or 0) + (args.num_effect_modifiers or 0)

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Build configuration: load from file first, then override with CLI args
    if args.config:
        logging.info(f"Loading config from: {args.config}")
        config = SyntheticDataConfig.from_json(args.config)
        # Override with any explicitly provided CLI args
        # We check against defaults to see if user provided a value
        if args.clinical_question != DEFAULT_CLINICAL_QUESTION:
            config.clinical_question = args.clinical_question
        if args.dataset_size != 500:
            config.dataset_size = args.dataset_size
        if args.treatment_effect is not None:
            config.treatment_effect_prob = args.treatment_effect
        if args.target_treatment_rate != 0.5:
            config.target_treatment_rate = args.target_treatment_rate
        if args.target_control_outcome_rate is not None:
            config.target_control_outcome_rate = args.target_control_outcome_rate
        if args.enforce_positivity:
            config.enforce_positivity = True
        if args.min_treatment_rate != 0.1:
            config.min_treatment_rate_per_stratum = args.min_treatment_rate
        if args.max_treatment_rate != 0.9:
            config.max_treatment_rate_per_stratum = args.max_treatment_rate
        if args.target_logit_std != 2.0:
            config.target_logit_std = args.target_logit_std
        if args.num_features is not None:
            config.num_features = args.num_features
        if args.num_confounders is not None:
            config.num_confounders = args.num_confounders
        if args.num_effect_modifiers is not None:
            config.num_effect_modifiers = args.num_effect_modifiers
        if args.outcome_type != "binary":
            config.outcome_type = args.outcome_type
        if args.outcome_noise_std != 1.0:
            config.outcome_noise_std = args.outcome_noise_std
        # Two-stage generation overrides
        if args.min_events != 15:
            config.min_events_per_patient = args.min_events
        if args.max_events != 30:
            config.max_events_per_patient = args.max_events
        if args.note_separator != "\n\n<new_note>\n\n":
            config.note_separator = args.note_separator
        if args.drug_perturbation_prob != 0.3:
            config.drug_perturbation_prob = args.drug_perturbation_prob
        # Structured data overrides
        if args.structured_data:
            config.structured_data.enabled = True
        if args.no_encounters:
            config.structured_data.include_encounters = False
        if args.no_labs:
            config.structured_data.include_labs = False
        if args.no_hospitalizations:
            config.structured_data.include_hospitalizations = False
        if args.no_pros:
            config.structured_data.include_pros = False
        # Always use the CLI output directory (default ./synthetic_output) so a
        # saved config never redirects output into the dataset it came from.
        config.output_dir = args.output_dir
        if args.seed != 42:
            config.seed = args.seed
        # LLM overrides
        if args.api_url != "http://localhost:8000/v1":
            config.llm.api_base_url = args.api_url
        if args.api_key != "":
            config.llm.api_key = args.api_key
        if args.model != "openai/gpt-oss-120b":
            config.llm.model_name = args.model
        if args.max_tokens != 50000:
            config.llm.max_tokens = args.max_tokens
        _apply_dgp_factor_arguments(config, args)
    else:
        # Build config from CLI args; unset options keep the dataclass defaults.
        optional_overrides = {
            key: value
            for key, value in (
                ("treatment_effect_prob", args.treatment_effect),
                ("target_control_outcome_rate", args.target_control_outcome_rate),
            )
            if value is not None
        }
        config = SyntheticDataConfig(
            clinical_question=args.clinical_question,
            dataset_size=args.dataset_size,
            target_treatment_rate=args.target_treatment_rate,
            **optional_overrides,
            enforce_positivity=args.enforce_positivity,
            min_treatment_rate_per_stratum=args.min_treatment_rate,
            max_treatment_rate_per_stratum=args.max_treatment_rate,
            target_logit_std=args.target_logit_std,
            num_features=args.num_features,
            num_confounders=args.num_confounders,
            num_effect_modifiers=args.num_effect_modifiers,
            outcome_type=args.outcome_type,
            outcome_noise_std=args.outcome_noise_std,
            min_events_per_patient=args.min_events,
            max_events_per_patient=args.max_events,
            note_separator=args.note_separator,
            drug_perturbation_prob=args.drug_perturbation_prob,
            structured_data=StructuredDataConfig(
                enabled=args.structured_data,
                include_encounters=not args.no_encounters,
                include_hospitalizations=not args.no_hospitalizations,
                include_labs=not args.no_labs,
                include_pros=not args.no_pros,
            ),
            output_dir=args.output_dir,
            seed=args.seed,
            llm=LLMConfig(
                api_base_url=args.api_url,
                api_key=args.api_key,
                model_name=args.model,
                max_tokens=args.max_tokens,
            ),
        )
        _apply_dgp_factor_arguments(config, args)

    # Save config to output directory before generation
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_output_path = output_dir / "generation_config.json"
    config.to_json(str(config_output_path))
    logging.info(f"Config saved to: {config_output_path}")

    # Run generation
    try:
        df, metadata = generate_synthetic_dataset(
            config=config,
            num_workers=args.num_workers,
            show_progress=True,
            dgp_metadata_path=args.dgp_metadata,
        )

        print(f"\n✓ Generated {len(df)} patients")
        print(f"  - Treatment rate: {df['treatment_indicator'].mean():.1%}")
        if config.outcome_type == "continuous":
            print(f"  - Outcome mean: {df['outcome_indicator'].mean():.2f} (std: {df['outcome_indicator'].std():.2f})")
        else:
            print(f"  - Outcome rate: {df['outcome_indicator'].mean():.1%}")
        if config.enforce_positivity:
            print(f"  - Positivity enforcement: ON (min={config.min_treatment_rate_per_stratum:.0%}, max={config.max_treatment_rate_per_stratum:.0%})")
        if "num_notes" in df.columns:
            print(f"  - Notes per patient: {df['num_notes'].mean():.1f} avg ({df['num_notes'].min()}-{df['num_notes'].max()} range)")
        print(f"  - Config: {config.output_dir}/generation_config.json")
        print(f"  - Dataset: {config.output_dir}/dataset.parquet")
        print(f"  - Metadata: {config.output_dir}/metadata.json")

    except Exception as e:
        logging.error(f"Generation failed: {e}", exc_info=True)
        sys.exit(1)

    # Optional: Extract explicit features from generated text
    if args.extract_features:
        confounders = metadata.get("features", metadata.get("confounders", []))
        if not confounders:
            logging.warning("No explicit features in metadata -- skipping extraction")
        else:
            try:
                print(f"\n--- Explicit Feature Extraction ---")
                print(f"Extracting {len(confounders)} features from clinical text...")

                df_extracted, metrics = run_confounder_extraction(
                    df=df,
                    confounders=confounders,
                    output_dir=config.output_dir,
                    model_name=args.model,
                    api_url=args.api_url,
                    api_key=args.api_key if args.api_key else "EMPTY",
                    batch_size=args.extraction_batch_size,
                    max_text_tokens=args.extraction_max_text_tokens,
                    max_completion_tokens=args.extraction_max_completion_tokens,
                    reasoning_marker=args.reasoning_marker,
                )

                if metrics:
                    agg = metrics.get("aggregate", {})
                    if agg.get("categorical_accuracy") is not None:
                        print(f"  - Categorical accuracy: {agg['categorical_accuracy']:.4f}")
                    if agg.get("mean_continuous_correlation") is not None:
                        print(f"  - Mean continuous correlation: {agg['mean_continuous_correlation']:.4f}")
                print(f"  - Saved: {config.output_dir}/dataset_with_extraction.parquet")
                print(f"  - Metrics: {config.output_dir}/dataset_with_extraction.metrics.json")

            except Exception as e:
                logging.error(f"Confounder extraction failed: {e}", exc_info=True)
                print(f"\n⚠ Confounder extraction failed (dataset was saved successfully)")


if __name__ == "__main__":
    sys.exit(main())
