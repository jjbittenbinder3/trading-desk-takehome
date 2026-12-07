# AI usage

**Tool.** Claude Code in VS Code (Claude Opus and Claude Fable models).

**Delegated.** Almost all of the code and the first pass of the analysis: every script in `src/`, the four answer files, the Monday screen, and the first drafts of `REPORT.md` and this note.

**What I did myself.**

- Set the direction for the early work: asked for the news-reaction analysis (how fast each book and our own line react to injury news, and which accounts bet inside that gap), had the odds feed cleaned into a copy with the original left untouched, and asked for an independent model of the lines from season results as a cross-check on the books.
- Rebuilt everything from scratch with `./run_all.sh` and checked the answer files matched.
- Asked whether the fair lines could have used anything not known at tip-off, such as the game results. The AI rebuilt them from a copy of the data with every result, box score, in-game score and bet outcome scrambled: all 18 lines came out identical, and shifting one book's pre-game line changed only that game, so the test could catch a leak. (The book weights pool pre-game prices from all 18 games, so Friday's weights use Sunday's prices, though no outcomes.)
- Checked two answers by hand in a spreadsheet, and both matched. For game g01's fair line: converted BOOK_A's last pre-game prices to a margin and total (odds to probability, vig removed, probability to points), blended the three books 70/22/8, and arrived at the answer file's spread, total and win probability. I took each book's three-hour average from the detail file rather than recomputing it. For bad bet B00004: recomputed the customer's chance of winning, their EV (+7.7%) and our expected cost ($165) from the fair total when the bet was placed.
- Made the policy calls in the report and pushed back on the AI's conclusions, listed below.
- Had next weekend's expected profit added to the Monday screen: overall, by customer type, and per large ticket.

## Every time I pushed back or made the call

**Where I went against what the AI recommended**

1. **Sharp limits.** The AI capped every limit-list account at a flat $100 on every market. I asked whether $100 was still worth a sharp's while. It isn't: at a ~7% edge it is $7 a bet, and the AI's own replay showed a typical sharp's expected profit falling from $685 a weekend to $47. Its report had claimed limited sharps would keep betting and keep showing us our mistakes; the numbers said they would leave. The brief says the book takes sharp action on purpose, for the information, so I replaced the flat cap with a tiered one: game lines $250 when the market opens rising to $500 at tip, and $150 on in-play (live prices are harder to make), props and parlays. Replayed on this weekend, the limited accounts would have expected $3,124 instead of $21,513.
2. **How new accounts get limited.** The AI limited any account under 45 days old whose typical bet was $1,000 or more. I rejected that: sharp should be judged on whether they beat our prices, not on how much they bet. The rule now needs at least 6 priced bets whose average beats our prices by more than luck would explain (t ≥ 2). Betting longer makes that harder to pass, not easier: run on all 374 accounts at any age, no ordinary account passes. Three accounts flagged only for betting big came off the limit list (36 became 33), and 18 bets that had been counted as "known sharp, full stake" came off the bad-bet list.

3. **Correlated parlays.** I asked for a check of whether correlated parlays were hurting the book. The AI's write-up called them a small problem: about $1,500 a weekend, with most of the $41,700 lost on parlays down to the VIP's luck. I disagreed with that framing. Our parlay pricing ignores correlation entirely, our whole margin disappears on parlays whose legs win together, and a sharp pair is already exploiting it at +17% EV. That is a structural leak that grows with volume, so the report now says to fix it by pricing parlays jointly.

**Where I questioned the AI and the answer changed**

4. **How lucky the VIP was.** The AI called acct_1693's $69,200 win luck and put the odds at 1 in 280. I asked it to justify that. The 1 in 280 covered only nine of the 15 bets; the full test came out at about 1 in 470, a weaker basis for "just luck" than it had implied. The evidence the call now rests on came out of that question: the account beat our close on 23% of 90 earlier bets, and the one game where the line moved its way had a public "questionable" tag hours before.
5. **Book accuracy without a true line.** I asked how the AI could measure each book's error when nobody knows the true line, and then how each book did against the actual results. The second check showed the results cannot rank the books: all three miss by about 13 points and differ by 0.3, so it would take about 2,500 games. That is why the 70/22/8 weights come from how the books disagree with each other, and the report now says so.

**Judgment calls that were mine**

6. **The VIP's limits.** The AI flagged that $29,800 of next weekend's worst case is two long-shot parlays from acct_1693. I kept their limits unchanged, parlays included, and chose to monitor instead. I believe they got lucky on bets that are negative EV for them. The decision depends on how big a drawdown the book can absorb, which the data does not show.
7. **In-play delay of 8 seconds.** The data showed 7 s stops 17 of the 18 latency bets and 8 s stops all 18. I chose 8: it covers the evidence with a margin, it is in the range books commonly use, and it re-quotes only about 10% of ordinary live bets.

**Errors the AI found in its own work, not found by me.** A calibration test that leaked the answer into the line. A sharp-money rule that at first gave sharp accounts a better price. A random seed that changed between runs and moved about 15 borderline bets in and out of the bad-bet list. Two different profit figures for the same quotes on different pages.

**Least certain parts of the analysis.** The prop model's probabilities bet by bet, and the 10 new accounts limited on 6 to 12 bets each.
