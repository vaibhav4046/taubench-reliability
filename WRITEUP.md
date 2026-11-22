# Making a small agent more reliable on tau2-bench: what helped, what hurt

## The question

A customer-service agent that solves a task on one try and fails it on the next is not
ready for real customers. tau-bench measures this with pass^k: the chance that an agent
solves the same task on all k tries. Strong models lose a lot of score as k grows. I
wanted to know whether simple, general changes around a model can raise pass^k, and
whether they still help on tasks I never tuned on.

The whole study runs on one laptop GPU (RTX 3050, 6 GB), with no paid API, using a 4-billion-parameter model, qwen3.5:4b in Q4_K_M, served by llama.cpp. The same
model plays the agent, the simulated customer and the judge. Absolute numbers are low
and noisy, but every arm gets the same model, simulator, judge, seed and tasks.

## Setup

I used the retail domain of tau2-bench (commit 768f3d8). tau2 ships its own train/test
split of the retail tasks. I sampled 15 dev tasks from train and 20 test tasks from test,
with a fixed seed, and ran every task twice (k = 2). I tuned only on dev. I kept a change only if it raised dev pass^k. I ran the test set once per arm,
after the final version was frozen. No task-specific rules, no copied expected actions.

## What went wrong in the baseline

Before changing anything, I labelled every failed dev run. The biggest group was "right
tool, wrong arguments", and reading those by hand, most were the wrong product variant:
the agent found the right lamp but picked the wrong colour or the wrong power source.
The next group was runs with no write at all, where the agent never got as far as
changing anything. A few of these began with the 4B customer simulator making up an
order number or an address. There was also one whole order cancelled where a single
item should have changed, and one crash caused by a tool call whose arguments were not
valid JSON.

## Two fixes and one safety net

**A write verifier.** Before any call that changes the database, a second call to the
model checks it against the policy and the conversation: is it allowed, did the user
confirm it, does every argument come from the conversation? If not, the call is blocked
and the agent sees the reason and tries again.

**Working rules.** Four general rules were added to the system prompt. Keep a list of
everything the user asked for and check it before ending. When choosing by attributes,
compare every attribute of every option. Look in data you already fetched before asking
the user. Do exactly the requested action and nothing bigger.

**JSON retry.** If a tool call is not valid JSON, sample again instead of crashing.

## Results

The verifier, combined with the rules, made things clearly worse on dev: pass^1 fell from
0.433 to 0.233 and pass^2 from 0.200 to 0.067. The number of runs with no write at all
more than doubled (5 to 11) and handoffs to a human rose from 2 to 5. The transcripts
show why. The small reviewer blocked calls the customer had already confirmed. The agent
then gave up, and its handoff notes said that "the system is blocking" the change. A
checker only helps if it is more accurate than the thing it checks. Here it was the same
small model, so it added a second source of error. I dropped it.

The rules plus the JSON retry, with no verifier, raised dev pass^1 to 0.600 and pass^2 to
0.400. That became the final version. The retry never fired in any of its runs, so the
gain is from the rules.

On the 20 held-out test tasks, run once:

| | pass^1 | pass^2 |
|---|---|---|
| baseline | 0.375 | 0.200 |
| final | 0.450 | 0.350 |

Scoring only the final database state, without the 4B judge, gives the same direction
(pass^2 0.250 to 0.400). Per task, 4 tasks improved, 2 got worse and 14 did not change.
That split is far from statistically significant (sign test p = 0.69). The honest
reading is "the rules probably help a little, and they help pass^2 more than pass^1", not
"the rules fix reliability".

## What I take from it

First, measure reliability with pass^k and not only pass^1. The final version gained more
at k = 2 than at k = 1, which is the property a deployed agent needs.

Second, an extra LLM check is not free. It can block good actions as well as bad ones,
and a model that gets blocked tends to give up. A reviewer should be stronger than the
agent it reviews, or its block rate should be measured before it ships.

Third, the dev gain (+0.17 pass^1) shrank on test (+0.075). I wrote the rules after
reading dev failures, and some of the dev gain was fitting to those 15 tasks. Keeping a
held-out set and running it once is what made that visible.

## Limits

The sample is small (20 test tasks, two tries each, one seed). One 4B model plays every
role, so customer and judge errors add noise. The numbers cannot be compared with the
tau2 leaderboard. I did not test the verifier with a stronger reviewer model, and I did
not test the retry alone, because it never triggered. 
Raw results, scripts and exact commands are in this repo.
