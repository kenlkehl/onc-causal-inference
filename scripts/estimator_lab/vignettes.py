"""Synthetic statements only for evaluation of text measurements.

Each section contains six reports. The first three fields give alternative
wordings of one observation. The next three describe a second possible
observation. A patient may supply either observation in either state of
the latent variable. Writers, case mix and the assignment of sentences to
documents are experimental variables. Estimators never import this file.
"""

STATEMENTS = """
Drove here alone | Came in by car on own | I drove myself to clinic | Had to wait for a lift | Depended on someone for a ride | Getting here meant asking for a lift
Prefers the first slot | Early visits work well | Book me for the first appointment | Can only arrive after noon | Morning visits are difficult to attend | Getting here before lunch rarely works
Obtains prescriptions locally | Picks up meds around the corner | The pharmacy is a block from home | Asks for medication by mail | Needs home shipment of prescriptions | Please send the refill to the house
Will return for blood work | Can come back for labs | Coming in for another blood draw is fine | Wants labs on visit days | Requested same day blood work | I need to combine the draw with another visit
Made the extra scan visit | Returned for additional imaging | I managed a second trip for the scan | Was unable to return for imaging | Missed a separate appointment for scans | I could not make another trip for the scan
Has several routes home | Multiple options for return travel | I have a choice of ways to get home | Has to catch the last shuttle | Return trip depends on the hospital bus | I must leave in time for the last ride back

Finishes a full plate | Eats a normal dinner | I usually clean my plate | Stops after a few bites | Becomes full early in a meal | I push the plate away almost immediately
Likes the smell of cooking | Kitchen aromas are appealing | Dinner smells good again | Avoids the kitchen at mealtimes | Cooking odors are a problem | I stay away when food is on the stove
Eats breakfast on waking | Morning meals are routine | I start the day with breakfast | Often skips breakfast | Little intake in the morning | I seldom eat before lunch
Looks forward to restaurants | Excited to dine out | I still enjoy going out for meals | Skips dinner invitations | Has stopped eating out with friends | I pass when people invite me to dinner
Uses ordinary dishes | Serves usual portions | I use the same dinner plate as before | Now uses a small bowl | Has switched to smaller dishes | A saucer holds all I can manage
Coffee tastes familiar | Usual flavor of coffee | My coffee tastes the way it always has | Describes metal taste with coffee | Coffee has an odd aftertaste | My morning cup tastes like pennies

Climbs stairs without pausing | Walks straight up the staircase | I go up a flight in one go | Rests on the landing | Has to stop between floors | I take a break halfway upstairs
Still mows the lawn | Does yard work as usual | I tend the garden myself | Leaves yard work to others | Gets help with outdoor chores | A neighbor does the garden now
Walks through the entire store | Shops all the aisles on foot | I walk the length of the market | Uses a cart for support | Leans on the trolley when shopping | I hold onto the basket to get around the store
Carries laundry up from downstairs | Brings up the washing alone | I can bring the basket upstairs | Divides laundry into several trips | Takes washing upstairs a little at a time | I split the basket into smaller loads
Showers standing up | Stands throughout bathing | I stay on my feet in the shower | Sits to wash | Uses a shower chair | I need a seat when I bathe
Walked from parking lot | Came on foot from the garage | I walked over from my parking space | Requested curbside drop off | Asked to be let out at the door | I needed a ride up to the entrance

Opens jars independently | Twists lids off unaided | I open the jars in my kitchen | Needs help with lids | Someone else opens bottles | I get help to turn the cap
Keeps wearing button shirts | Buttons clothing as usual | I still wear shirts with buttons | Switched to pullovers | Now avoids buttons | I prefer tops that go over my head
Writes legibly | Handwriting unchanged | People can read my notes | Finds signatures difficult | Struggles to sign forms | It takes several tries to write my name
Sorts coins at checkout | Can handle loose change | I count change at the register | Drops small coins | Has trouble picking up change | Pennies slip through my fingers
Threads a needle | Can still do needlework | I sew as I always did | Has set sewing aside | Cannot thread the needle easily | Stitching small things is a struggle
Texts on phone easily | Uses the keypad as usual | I can type on my phone | Uses voice dictation for messages | Switched from typing to voice input | I dictate my texts these days

Checks the portal each day | Reviews online messages regularly | I log on every morning | Rarely opens the portal | Online inbox seldom checked | I forget to read messages on the site
Got the video link working | Joined the remote visit on time | I signed into the call by myself | Could not connect for video | Had difficulty joining the online visit | I never got the video call to work
Uploaded the requested photo | Sent picture through the app | I attached a photo in the app | Brought a printed photo | Hand carried the image on paper | I made a print for the nurse
Saves instructions on phone | Uses an electronic copy of the plan | My phone holds all the instructions | Requests paper instructions | Asks for a printed plan | I want a copy to take home on paper
Filled in survey online | Submitted electronic questionnaire | I answered the questions on the website | Completed the paper survey | Used a pen to fill out the forms | I did the questionnaire on paper
Refills requested through app | Orders medications online | I use the website to ask for refills | Calls for refills | Requests prescriptions over the phone | I ring the office when I run low

Sleeps through the night | Reports uninterrupted nights | I sleep until morning | Wakes repeatedly | Reports frequent nighttime awakenings | I wake up several times overnight
Feels rested on waking | Refreshed in the morning | I feel ready for the day when I wake | Wakes feeling worn out | Still tired first thing | I feel drained when the alarm goes off
Reads before bed then falls asleep | Drops off soon after reading | A page or two and I am asleep | Lies awake for hours | Long delay before sleep | I watch the clock for half the night
No daytime dozing described | Stays awake during the day | I get through the day without a nap | Nods off on the couch | Falls asleep watching television | I doze during the afternoon news
Has a steady bedtime | Turns in at a regular hour | I go to bed at the same time each night | Bedtime varies widely | Has an irregular bedtime | When I fall asleep is anyone's guess
One pillow is enough | Comfortable with the usual pillow | My usual pillow works fine | Keeps rearranging pillows overnight | Changes positions many times at night | I keep tossing and turning in bed

Relative took notes today | Family member recorded the discussion | My cousin wrote things down for me | Recorded the plan alone | Made own notes without assistance | I wrote everything down myself
Someone checks in every evening | Regular evening contact from friends | Somebody calls me each night | Can go days without a call | Telephone contact is infrequent | The phone is quiet most evenings
Neighbor brought groceries | Others helped stock the fridge | A friend dropped off the shopping | Purchased own groceries | Handled food shopping alone | I did my own shopping
Friend holds a spare key | Someone nearby can unlock the door | The neighbor has a key to my place | Only patient has keys | No spare key with anyone else | Nobody else has a key to my home
Has company at supper | Eats evening meal with others | There is someone at my table for dinner | Usually dines alone | Eats the evening meal solo | I eat on my own most nights
Has backup for pet care | Others can feed the animals | A friend can look after the cat | Unsure who could mind pets | Lacks a backup for animal care | I worry who would feed the dog

Maintains a dose log | Marks each dose in a notebook | I check off each pill on a list | Relies on memory for doses | Does not keep a medication record | I try to remember what I took
Brought an updated list | Carried a current medication sheet | My drug list is up to date | Brought an old list | Medication sheet out of date | My list is from last year
Knew the tablet strength | Recalled exact pill strength | I can tell you the number on the label | Unsure of tablet strength | Could not state the pill dose | I would have to look at the bottle
Uses a weekly pill box | Sorts pills into dated compartments | I put the tablets in a seven day organizer | Takes pills from several bottles | Keeps medications in separate containers | I use the original bottles
Asked about timing with meals | Confirmed food instructions | I checked whether to take it with lunch | Could not recall food instructions | Unclear when to take tablets with food | I forget if I should eat first
Arranged refill in advance | Ordered before supply ran out | I placed the order a week early | Called after taking the last pill | Waited until the bottle was empty | I used my last tablet before calling
"""
