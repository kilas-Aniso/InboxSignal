# Labeling guide

Every recruiting email gets exactly one label. Decide by **what the email asks or tells the candidate now**, not by which words appear in it.

All examples below are made up. Real emails are never used as examples (PLAN.md section 2, rule 2).

## Labels

### `REJECTED` (Rejected)
The company will not move forward with this application.
- "After careful review, we have decided to move forward with other candidates for the Data Analyst Intern role."
- "Unfortunately, the position has been filled. We encourage you to apply for future openings."

### `INTERVIEW` (Interview)
A request to schedule, confirm or reschedule any conversation with a person: recruiter call, phone screen, technical interview, final round, or a recorded video interview.
- "We'd like to invite you to a 30-minute call with our recruiting team. Please pick a time that works for you."
- "Your technical interview is confirmed for Tuesday at 2:00 PM ET."

### `ASSESSMENT` (Online Assessment)
A request to complete a test without a live interviewer: online assessment, coding challenge (HackerRank, Codility, CodeSignal), take-home project, or a game-based or personality test.
- "Please complete the following HackerRank assessment within 5 days."
- "As the next step, we invite you to complete a short online assessment."

### `RECEIVED` (Application Received)
Confirms an application was submitted or received. No decision and no action yet.
- "Thank you for applying to the Software Engineering Intern position. We have received your application."
- "Your application has been submitted successfully. If your experience matches, we will be in touch."

### `OTHER` (Other)
Anything else: newsletters, job alerts, event invites, talent community sign-ups, account or email verification, privacy notices, candidate surveys, withdrawal confirmations, offer paperwork.
- "Welcome to our Talent Community! You'll receive updates about roles that match your interests."
- "How was your candidate experience? Take our 2-minute survey."

## Hard cases

| Situation | Label | Why |
|---|---|---|
| A rejection that invites you to apply again or join the talent community | `REJECTED` | The decision on this application is no |
| A rejection after an interview or assessment ("thank you for interviewing with us...") | `REJECTED` | Mentions of past steps don't matter |
| An assessment invite sent after a recruiter call | `ASSESSMENT` | The current ask is the test |
| A recorded one-way video interview (HireVue and similar) | `INTERVIEW` | It is an interview, even without a live person |
| An application confirmation that says "you may be invited to an assessment or interview" | `RECEIVED` | Nothing is being asked yet |
| A reminder to finish an assessment that was already sent | `ASSESSMENT` | Same ask, again |
| A confirmation that you withdrew your application | `OTHER` | Not a company decision |
| A request for availability for an interview | `INTERVIEW` | Scheduling counts |
| An offer letter or offer call | `OTHER` | Not one of the four pipeline steps (rare; flag it for me) |
| An email in French, or English plus French | Same rules | Decide from the meaning |

If two labels seem to fit, choose the one that describes the **newest** step in the email.
