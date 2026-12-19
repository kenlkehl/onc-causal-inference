"""A research estimator from observed study data and dated notes.

Both treatment groups must be present in the context. Rows in the query can
be scored together or separately. Treatment 1 minus treatment 0 defines the
sign of the reported effect. No simulator or benchmark is imported here.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import network
from .orient import Orientation
from .study import Study


def _checked(root, name, digests):
    if not isinstance(name, str) or name not in digests or Path(name).name != name:
        raise ValueError("unexpected artifact name")
    path = (root / name).resolve(strict=True)
    if path.parent != root or not path.is_file():
        raise ValueError("artifact outside bundle")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digests[name]:
            raise ValueError(f"damaged model component {name}")
    return path


def _validate(history):
    if history is None or len(history) == 0:
        return False
    for note in history:
        if not isinstance(note, dict) or not isinstance(note.get("text"), str):
            raise TypeError("supply dated text as a list of note dictionaries per patient")
        value = note.get("day_from_index")
        if (
            not isinstance(value, (np.floating, np.integer, float, int))
            or not np.isfinite(value)
            or value > 0
        ):
            raise ValueError("need finite pretreatment days relative to index")
    return any(note["text"].strip() for note in history)


def _present(records):
    return np.asarray([j for j, h in enumerate(records) if _validate(h)], dtype=int)


@dataclass(frozen=True)
class TextReader:
    encoders: tuple
    transform: Orientation
    background: object = None
    local_width: int = 0
    statements: object = None
    visit_groups: int = 0
    word_factors: str | None = None
    report_encoder: object = None
    report_alternatives: bool = True
    report_fragments: bool = False
    document_context: bool = False
    more_terms: bool = False
    numbers: bool = False

    def _neural(self, records, present):
        x = np.full((len(records), self.transform.matrix.shape[1]), np.nan)
        if len(present):
            valid = [records[j] for j in present]
            raw = np.column_stack([encoder.encode(valid) for encoder in self.encoders])
            x[present] = self.transform.apply(raw).astype(np.float32)
        return x

    def read(self, context, query):
        from .opposition import Opposition

        if len(context) == 0 or len(query) == 0:
            raise ValueError("expected both context and query")
        a, b = _present(context), _present(query)
        if not len(a):
            raise ValueError("supply at least one nonempty context history")
        c = self._neural(context, a)
        q = self._neural(query, b)
        columns = pairs = 0
        if self.local_width and len(a) >= 10:
            valid = [context[j] for j in a]
            new = [query[j] for j in b]
            if self.statements is not None:
                left, right = self.statements.project(valid, new, self.background, self.local_width)
            else:
                fitted = Opposition.fit(valid, self.background, width=self.local_width)
                pairs = int(fitted.paired.sum())
                left = fitted.transform(valid)
                right = fitted.transform(new) if new else np.empty((0, left.shape[1]))
            columns = left.shape[1]
            if columns:
                cl = np.full((len(c), columns), np.nan)
                ql = np.full((len(q), columns), np.nan)
                cl[a] = left
                ql[b] = right
                c = np.column_stack([c, cl])
                q = np.column_stack([q, ql])
        timing = 0
        if self.visit_groups and len(a) >= 10:
            from .visit_topics import VisitTopics

            temporal, context_times = VisitTopics.fit([context[j] for j in a], k=self.visit_groups)
            timing = context_times.shape[1]
            tc = np.full((len(c), timing), np.nan)
            tq = np.full((len(q), timing), np.nan)
            tc[a] = context_times
            tq[b] = temporal.transform([query[j] for j in b])
            c = np.column_stack([c, tc])
            q = np.column_stack([q, tq])
        factors = 0
        if self.word_factors and len(a) >= 16:
            valid = [context[j] for j in a]
            if self.word_factors == "enriched":
                from .enrichment import Enriched

                words = Enriched.fit(valid, self.background)
            elif self.word_factors == "context":
                from .inventory import WordInventory

                words = WordInventory.fit(valid)
            elif self.word_factors == "statements":
                from .phrase_groups import PhraseGroups

                method = PhraseGroups
                if self.document_context:
                    from .neighbors import DocumentFactors

                    method = DocumentFactors
                elif self.report_fragments:
                    from .spans import FragmentFactors

                    method = FragmentFactors
                words = method.fit(
                    valid, encoder=self.report_encoder, restrict=self.report_alternatives
                )
            elif self.word_factors == "frequency":
                from .incidence import WordFactors

                words = WordFactors.fit(valid, method="categorical", allow_empty=True)
            else:
                raise ValueError("unknown factor vocabulary")
            if words is not None:
                scores = words.fitted if self.document_context else words.transform(valid)
                factors = scores.shape[1]
                if factors:
                    aux_c = np.full((len(c), factors), np.nan)
                    aux_q = np.full((len(q), factors), np.nan)
                    aux_c[a] = scores
                    if len(b):
                        aux_q[b] = words.transform([query[j] for j in b])
                    c = np.column_stack([c, aux_c])
                    q = np.column_stack([q, aux_q])
        if self.more_terms and len(a) >= 128:
            from .lexical_axes import supplement

            valid = [context[j] for j in a]
            new = [query[j] for j in b]
            local_c, local_q = supplement(valid, new, self.background, c[a], q[b])
            extra = local_c.shape[1]
            u = np.full((len(c), extra), np.nan)
            v = np.full((len(q), extra), np.nan)
            u[a] = local_c
            v[b] = local_q
            c = np.column_stack([c, u])
            q = np.column_stack([q, v])
            factors += extra
        numeric = 0
        if self.numbers and len(a) >= 48:
            from .quantities import Quantities

            basis, observed = Quantities.fit([context[j] for j in a], phrases=True)
            numeric = observed.shape[1]
            if numeric:
                measured = np.full((len(c), numeric), np.nan)
                new_measured = np.full((len(q), numeric), np.nan)
                measured[a] = observed
                if len(b):
                    new_measured[b] = basis.transform([query[j] for j in b])
                c = np.column_stack([c, measured])
                q = np.column_stack([q, new_measured])
        stats = {
            "numeric_columns": numeric,
            "factor_columns": factors,
            "timing_columns": timing,
            "missing_histories": len(c) - len(a),
            "missing_query_histories": len(q) - len(b),
            "neural_columns": self.transform.matrix.shape[1],
            "local_columns": columns,
            "opposing_pairs": pairs,
            "semantic_columns": columns if self.statements is not None else 0,
        }
        return c, q, stats


@dataclass(frozen=True)
class Estimator:
    model: dict
    reader: TextReader | None = None

    @classmethod
    def load(cls, directory, *, device="cpu", with_text=True):
        """Load a local study model. Check each file before using it."""
        root = Path(directory).resolve(strict=True)
        spec = json.loads((root / "model.json").read_text())
        if spec["version"] != 1:
            raise ValueError("unknown bundle version")

        def artifact(name):
            return _checked(root, name, spec["sha256"])

        model = network.load(artifact(spec["regression"]))
        cfg = spec.get("reader")
        if not with_text or cfg is None:
            return cls(model)
        from .lexical import LexicalEncoder
        from .phrases import Background

        enc = tuple(LexicalEncoder.load(artifact(k), device) for k in cfg["encoders"])
        transform = Orientation.load(artifact(cfg["orientation"]))
        d = sum(e.direct.out_features for e in enc)
        if (
            d < 1
            or transform.center.shape != (d,)
            or transform.matrix.ndim != 2
            or transform.matrix.shape[0] != d
            or not np.isfinite(transform.matrix).all()
            or not np.isfinite(transform.center).all()
        ):
            raise ValueError("invalid text projection")
        size = cfg.get("local_width", 0)
        if not isinstance(size, int) or size < 0:
            raise ValueError("invalid local width")
        background = Background.load(artifact(cfg["background"])) if size else None
        groups = cfg.get("visit_groups", 0)
        if not isinstance(groups, int) or groups < 0:
            raise ValueError("invalid topic count")
        return cls(model, TextReader(enc, transform, background, size, visit_groups=groups))

    def with_quantities(self):
        """Add reproducible levels, changes and curvature learned in the study.

        Requires dated records. Estimates reliability from alternating
        dates in the context histories, without a list of measurement names
        or knowledge of the treatment or endpoints.
        """
        if self.reader is None:
            raise ValueError("need a text reader")
        return replace(self, reader=replace(self.reader, numbers=True))

    def with_local_vocabulary(self):
        """Measure patterns in the words left unexplained by the current reader.

        Use when at least 128 context patients have notes. The transformation
        learns from context records and a separate reference vocabulary.
        It does not see names of clinical features, treatments or outcomes.
        """
        if self.reader is None or self.reader.background is None:
            raise ValueError("need text encoder and word frequencies")
        return replace(self, reader=replace(self.reader, more_terms=True))

    def with_word_factors(self, *, method="context"):
        """Add up to 32 unnamed measurements from context word co-occurrence.

        Uses no labels. This experimental path assumes groups of noisy
        observations can point to a common two-state characteristic. It
        leaves other text, table and time measurements in the model.
        The default uses a regularized context correlation matrix.
        For controlled comparisons, "frequency" uses common words and
        "enriched" favors unusual terms relative to an outside reference.
        """
        if self.reader is None:
            raise ValueError("this bundle has no text encoder")
        if self.reader.word_factors == "statements":
            raise ValueError("select either word or report factors")
        if method not in ("context", "frequency", "enriched"):
            raise ValueError("unknown word factorization")
        if method == "enriched" and self.reader.background is None:
            raise ValueError("no reference population for vocabulary weighting")
        return replace(self, reader=replace(self.reader, word_factors=method))

    def with_report_factors(
        self,
        directory=None,
        *,
        device="cpu",
        batch=64,
        alternatives=True,
        fragments=False,
        document_context=False,
    ):
        """Add factors learned from reports that tend to appear together.

        An optional, locally installed sentence embedding model can provide
        soft matches to unseen wording. Learning the associations uses
        the context histories alone. Use alternatives=False to allow phrases
        with no recurring alternative. Choose either report or word factors.
        Set fragments=True to search within clauses for recurring pieces.
        This assumes some repeated words retain their meaning in isolation.
        Alternatively, document_context=True uses a local language encoder
        and within-note associations for new wording in query patients.
        """
        if self.reader is None:
            raise ValueError("this bundle has no text encoder")
        if document_context and (fragments or directory is None):
            raise ValueError("document transfer requires a report encoder and whole statements")
        if self.reader.word_factors not in (None, "statements"):
            raise ValueError("select either word or report factors")
        encoder = None
        if directory is not None:
            from .language import SentenceEncoder

            path = Path(directory)
            if not path.is_dir():
                raise ValueError("supply a local checkpoint directory")
            encoder = SentenceEncoder(path, device=device, batch_size=batch)
        return replace(
            self,
            reader=replace(
                self.reader,
                word_factors="statements",
                report_encoder=encoder,
                report_alternatives=alternatives,
                report_fragments=fragments,
                document_context=document_context,
            ),
        )

    def with_language_model(
        self, directory, *, device="cpu", batch=96, threshold=None, expanded=False, grouped=False
    ):
        """Optionally replace the local word pairs with Qwen3 sentence features.

        Supply an existing directory containing the Qwen3-Embedding-0.6B
        checkpoint. The default text path requires no external model.
        Set grouped=True to learn sets of alternative phrasings from
        co-occurrence patterns within the context. This option uses a
        similarity threshold of 0.56 by default, versus 0.34 for individual
        sentence prototypes.
        """
        if self.reader is None or not self.reader.local_width:
            raise ValueError("this bundle has no local vocabulary")
        from .language import StatementReader

        path = Path(directory)
        if not path.is_dir():
            raise ValueError("supply a local checkpoint directory")
        extra = StatementReader.load(
            path,
            device=device,
            batch=batch,
            threshold=threshold,
            expanded=expanded,
            grouped=grouped,
        )
        return replace(self, reader=replace(self.reader, statements=extra))

    def study(
        self,
        *,
        treatment,
        y,
        endpoint,
        x=None,
        query_x=None,
        notes=None,
        query_notes=None,
        streams=None,
        query_streams=None,
        series=None,
        query_series=None,
        summaries=("last",),
        event=None,
        horizon=None,
        embedded=0,
        embedding_rank=None,
    ):
        """Construct exactly the features that will enter the fitted regression.

        Use a 2D table for each group of patients when structured columns
        are available. Text alone requires only notes for both groups. The
        optional embedded count refers to trailing features of the supplied
        table, and is independent of text learned by this reader. The
        optional embedding_rank uses only this trailing block. For
        repeated measurements, supply one dict with "days" and "values"
        per patient. Common temporal directions are learned on the context
        alone. Use None for a missing stream. For asynchronous scalar series,
        supply a mapping of keys to sequences of (day, value) pairs per patient.
        """
        if any(
            (a is None) != (b is None)
            for a, b in [
                (x, query_x),
                (notes, query_notes),
                (streams, query_streams),
                (series, query_series),
            ]
        ):
            raise ValueError("context and query sources differ")
        if x is None and notes is None and streams is None and series is None:
            raise ValueError("supply a table, dated histories or repeated measurements")
        n = len(treatment)
        info = {}
        if x is None:
            x = np.empty((n, 0))
            source = next(v for v in (query_notes, query_streams, query_series) if v is not None)
            query_x = np.empty((len(source), 0))
        x = np.asarray(x, dtype=float)
        query_x = np.asarray(query_x, dtype=float)
        if x.ndim != 2 or len(x) != n or query_x.ndim != 2 or x.shape[1] != query_x.shape[1]:
            raise ValueError("unaligned tables")
        if not isinstance(embedded, (int, np.integer)) or not 0 <= embedded <= x.shape[1]:
            raise ValueError("invalid trailing embedding")
        if embedding_rank is not None:
            from .embedding import reduce_embedding

            x, query_x, embedded, report = reduce_embedding(x, query_x, embedded, embedding_rank)
            info["embedding"] = report
        if notes is not None:
            if self.reader is None:
                raise ValueError("this bundle has no text encoder")
            if len(notes) != n or len(query_notes) != len(query_x):
                raise ValueError("unaligned histories")
            context, query, reading = self.reader.read(notes, query_notes)
            info.update(reading)
            cut = x.shape[1] - embedded
            x = np.column_stack([x[:, :cut], context, x[:, cut:]])
            query_x = np.column_stack([query_x[:, :cut], query, query_x[:, cut:]])
        if streams is not None:
            from .temporal import Trajectory

            if len(streams) != n or len(query_streams) != len(query_x):
                raise ValueError("unaligned temporal measurements")
            time = Trajectory.fit(streams)
            left = time.read(streams, summaries=summaries)
            right = time.read(query_streams, summaries=summaries)
            cut = x.shape[1] - embedded
            x = np.column_stack([x[:, :cut], left, x[:, cut:]])
            query_x = np.column_stack([query_x[:, :cut], right, query_x[:, cut:]])
            info.update(
                temporal_columns=left.shape[1],
                missing_streams=sum(t is None for t in streams),
                missing_query_streams=sum(t is None for t in query_streams),
            )
        if series is not None:
            from .irregular import Irregular

            if len(series) != n or len(query_series) != len(query_x):
                raise ValueError("unaligned asynchronous measurements")
            fitted, left = Irregular.fit(series)
            right = fitted.read(query_series)
            cut = x.shape[1] - embedded
            x = np.column_stack([x[:, :cut], left, x[:, cut:]])
            query_x = np.column_stack([query_x[:, :cut], right, query_x[:, cut:]])
            info.update(series_channels=len(fitted.channels), series_columns=left.shape[1])
        s = Study(x, treatment, y, query_x, endpoint, event, horizon, embedded)
        return s, info

    def predict(self, *, diagnostics=False, order_repeats=None, context_ids=None, **inputs):
        """Return conditional means under 0 and 1, their difference, and its mean.

        The result targets the supplied query cohort. A larger estimate may
        be good or bad depending on the response definition. Causal
        interpretation requires exchangeability, overlap and consistency,
        plus assumptions about censoring for restricted survival time.
        """
        if order_repeats is not None:
            from .arrangement import average, prepare

            inputs = prepare(inputs, context_ids)
            s, info = self.study(**inputs)
            pred = average(s, self.model, order_repeats, diagnostics=diagnostics)
        else:
            if context_ids is not None:
                raise ValueError("context_ids is used only with order_repeats")
            s, info = self.study(**inputs)
            pred = network.predict(s, self.model, diagnostics=diagnostics)
        if diagnostics:
            pred.update(info)
            pred["context_by_arm"] = [int(np.sum(s.a == v)) for v in (0, 1)]
        return pred
