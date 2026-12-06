# A-OKVQA (direct answer, val)

## Run `full`: paper prompts as printed (original grounder) (n = 1145)

| system | VQA acc | exact match | paper |
|---|---|---|---|
| single ovis (r0) | 56.2 | 52.5 | 61.0 |
| single minicpm (r0) | 50.3 | 46.8 | 55.7 |
| single qwenvl (r0) | 61.6 | 56.0 | 61.3 |
| r0 majority vote | 58.3 | 54.2 |  |
| r1 majority vote | 53.2 | 48.8 | 67.9 |
| DART (aggregator) | 51.5 | 47.1 | 68.9 |
| DART + early exit on unanimous r0 [R] | 52.2 | 47.8 |  |

Per-agent accuracy before/after discussion:

| agent | round 0 | round 1 | change | paper round 1 |
|---|---|---|---|---|
| ovis | 56.2 | 51.5 | -4.8 | 69.2 |
| minicpm | 50.3 | 49.0 | -1.4 | 66.8 |
| qwenvl | 61.6 | 54.5 | -7.1 | 68.6 |

Subset breakdown (Fig. 3):

| subset | n | r0 maj | r1 maj | DART | right→wrong | wrong→right |
|---|---|---|---|---|---|---|
| no tools (agents agreed) | 390 | 86.4 | 85.2 | 84.4 | 8 | 0 |
| tools | 755 | 43.8 | 36.6 | 34.5 | 124 | 45 |
| tool: attribute | 159 | 44.9 | 39.6 | 39.0 | 27 | 14 |
| tool: captioning | 9 | 40.7 | 29.6 | 29.6 | 1 | 0 |
| tool: detector | 23 | 62.3 | 69.6 | 68.1 | 1 | 2 |
| tool: grounder | 225 | 54.4 | 38.5 | 37.2 | 49 | 10 |
| tool: ocr | 53 | 42.8 | 34.6 | 38.4 | 8 | 4 |
| tool: reasoning | 507 | 39.8 | 32.3 | 29.7 | 87 | 26 |
| tool: spatial | 35 | 34.3 | 30.5 | 33.3 | 2 | 2 |

Official vs lenient (contains an annotator answer; diagnostic) (Fig. 5):

| system | official | lenient |
|---|---|---|
| r0 majority | 58.3 | 82.7 |
| r1 majority | 53.2 | 81.4 |
| DART | 51.5 | 81.3 |

Grounder calls: 225; 'found nothing': 186 (83%)

## Run `full_q`: + question restored in discussion (n = 1145)

| system | VQA acc | exact match | paper |
|---|---|---|---|
| single ovis (r0) | 56.2 | 52.5 | 61.0 |
| single minicpm (r0) | 50.3 | 46.8 | 55.7 |
| single qwenvl (r0) | 61.6 | 56.0 | 61.3 |
| r0 majority vote | 58.3 | 54.2 |  |
| r1 majority vote | 54.5 | 50.4 | 67.9 |
| DART (aggregator) | 52.2 | 48.1 | 68.9 |
| DART + early exit on unanimous r0 [R] | 52.4 | 48.3 |  |

Per-agent accuracy before/after discussion:

| agent | round 0 | round 1 | change | paper round 1 |
|---|---|---|---|---|
| ovis | 56.2 | 54.3 | -2.0 | 69.2 |
| minicpm | 50.3 | 51.6 | 1.3 | 66.8 |
| qwenvl | 61.6 | 55.2 | -6.4 | 68.6 |

Subset breakdown (Fig. 3):

| subset | n | r0 maj | r1 maj | DART | right→wrong | wrong→right |
|---|---|---|---|---|---|---|
| no tools (agents agreed) | 390 | 86.4 | 86.2 | 85.8 | 3 | 0 |
| tools | 755 | 43.8 | 38.2 | 34.8 | 121 | 42 |
| tool: attribute | 159 | 44.9 | 41.5 | 37.5 | 30 | 12 |
| tool: captioning | 9 | 40.7 | 29.6 | 29.6 | 1 | 0 |
| tool: detector | 23 | 62.3 | 68.1 | 68.1 | 0 | 1 |
| tool: grounder | 225 | 54.4 | 45.8 | 40.9 | 44 | 12 |
| tool: ocr | 53 | 42.8 | 33.3 | 32.1 | 10 | 3 |
| tool: reasoning | 507 | 39.8 | 33.7 | 30.6 | 81 | 26 |
| tool: spatial | 35 | 34.3 | 32.4 | 29.5 | 4 | 2 |

Official vs lenient (contains an annotator answer; diagnostic) (Fig. 5):

| system | official | lenient |
|---|---|---|
| r0 majority | 58.3 | 82.7 |
| r1 majority | 54.5 | 82.5 |
| DART | 52.2 | 81.6 |

Grounder calls: 225; 'found nothing': 186 (83%)

## Run `full_g`: + grounder query fixed (main configuration) (n = 1145)

| system | VQA acc | exact match | paper |
|---|---|---|---|
| single ovis (r0) | 56.2 | 52.5 | 61.0 |
| single minicpm (r0) | 50.3 | 46.8 | 55.7 |
| single qwenvl (r0) | 61.6 | 56.0 | 61.3 |
| r0 majority vote | 58.3 | 54.2 |  |
| r1 majority vote | 52.9 | 48.6 | 67.9 |
| DART (aggregator) | 51.4 | 47.1 | 68.9 |
| DART + early exit on unanimous r0 [R] | 52.1 | 47.7 |  |

Per-agent accuracy before/after discussion:

| agent | round 0 | round 1 | change | paper round 1 |
|---|---|---|---|---|
| ovis | 56.2 | 51.2 | -5.1 | 69.2 |
| minicpm | 50.3 | 49.5 | -0.8 | 66.8 |
| qwenvl | 61.6 | 54.1 | -7.5 | 68.6 |

Subset breakdown (Fig. 3):

| subset | n | r0 maj | r1 maj | DART | right→wrong | wrong→right |
|---|---|---|---|---|---|---|
| no tools (agents agreed) | 390 | 86.4 | 85.1 | 84.4 | 8 | 0 |
| tools | 755 | 43.8 | 36.3 | 34.3 | 130 | 47 |
| tool: attribute | 159 | 44.9 | 39.0 | 36.9 | 29 | 12 |
| tool: captioning | 9 | 40.7 | 29.6 | 29.6 | 1 | 0 |
| tool: detector | 23 | 62.3 | 69.6 | 63.8 | 2 | 2 |
| tool: grounder | 225 | 54.4 | 40.4 | 37.9 | 51 | 12 |
| tool: ocr | 53 | 42.8 | 35.2 | 36.5 | 8 | 3 |
| tool: reasoning | 507 | 39.8 | 31.6 | 29.7 | 91 | 28 |
| tool: spatial | 35 | 34.3 | 30.5 | 27.6 | 3 | 1 |

Official vs lenient (contains an annotator answer; diagnostic) (Fig. 5):

| system | official | lenient |
|---|---|---|
| r0 majority | 58.3 | 82.7 |
| r1 majority | 52.9 | 81.0 |
| DART | 51.4 | 81.3 |

Grounder calls: 225; 'found nothing': 12 (5%)

## RQ1a: answer drift, round 0 → round 1 (`full_g`, one row per agent answer)

| subset | n | same | more specific | less specific | different | more specific: right→wrong |
|---|---|---|---|---|---|---|
| no tools (agents agreed) | 1170 | 96.8 | 0.8 | 0.0 | 2.4 | 9/9 |
| tools used | 2249 | 45.0 | 9.8 | 2.8 | 42.4 | 147/221 |
| tool: attribute | 473 | 44.4 | 10.1 | 2.3 | 43.1 | 30/48 |
| tool: captioning | 26 | 42.3 | 7.7 | 3.8 | 46.2 | 2/2 |
| tool: detector | 67 | 50.7 | 3.0 | 0.0 | 46.3 | 1/2 |
| tool: grounder | 667 | 48.4 | 10.3 | 3.4 | 37.8 | 51/69 |
| tool: ocr | 158 | 47.5 | 7.6 | 2.5 | 42.4 | 10/12 |
| tool: reasoning | 1513 | 42.9 | 10.3 | 2.9 | 43.9 | 104/156 |
| tool: spatial | 104 | 49.0 | 6.7 | 1.0 | 43.3 | 2/7 |

Examples (right in round 0, more specific and scored wrong in round 1):

- What country do these planes belong to? | United States → United States of America | gt: ['united states', 'united states', 'usa']
- What interests the child most here? | The candle. → The cupcake with the candle | gt: ['candle', 'cake', 'candle flame']
- What is located on the shelves? | Books → books and a bust | gt: ['books', 'books', 'books']
- What period of the day does this photo reflect? | Afternoon → Late afternoon | gt: ['afternoon', 'evening', 'evening']
- Why is the person wearing a white jacket? | Chef → Chef's uniform | gt: ['chef uniform', 'chef', 'cooks uniform']
- Where are we at? | market → market area | gt: ['outdoor market', 'market', 'market']
- Where are we at? | Market → Market area | gt: ['outdoor market', 'market', 'market']
- What is the batter most likely preparing to do here? | Bunt → The answer is ambiguous; the batter could be preparing to bunt or hit the ball. | gt: ['bunt', 'bunt', 'swing']
- Why are the men's vests orange? | Safety → Safety visibility | gt: ['safety', 'safety', 'safety reflection']
- What festive season are these fruits usually ingested? | Christmas → The image does not provide enough evidence to conclude that it is related to Christmas. | gt: ['fall', 'christmas', 'fall']
- Which vegetable on the pizza would be risky for someone with a certain allergy? | Peppers → Green peppers | gt: ['mushrooms', 'cheese', 'mushroom']
- Which vegetable on the pizza would be risky for someone with a certain allergy? | Peppers → Green peppers | gt: ['mushrooms', 'cheese', 'mushroom']

# CV-Bench (test, 2,638)

## Run `fullg`: main configuration (n = 2638)

| system | overall(official) | 2D | 3D | task:Count | task:Depth | task:Distance | task:Relation |
|---|---|---|---|---|---|---|---|
| single ovis (r0) | 75.5 | 74.6 | 76.4 | 71.7 | 85.0 | 67.8 | 78.9 |
| single minicpm (r0) | 74.7 | 71.3 | 78.1 | 65.9 | 83.5 | 72.7 | 78.6 |
| single qwenvl (r0) | 79.3 | 75.9 | 82.8 | 66.4 | 86.5 | 79.0 | 89.2 |
| r0 majority vote | 78.9 | 75.9 | 81.9 | 70.4 | 87.0 | 76.8 | 83.2 |
| r1 majority vote | 77.6 | 76.0 | 79.2 | 69.4 | 83.5 | 74.8 | 85.2 |
| DART (aggregator) | 78.0 | 76.2 | 79.8 | 69.3 | 82.8 | 76.7 | 86.2 |
| DART + early exit on unanimous r0 [R] | 78.1 | 76.4 | 79.8 | 69.3 | 82.8 | 76.7 | 86.5 |

Tool routing by task:

| task | tools called |
|---|---|
| Count | {"(none)": 516, "detector": 239, "grounder": 16, "spatial": 22, "reasoning": 21} |
| Relation | {"(none)": 479, "spatial": 171} |
| Depth | {"(none)": 468, "spatial": 132, "reasoning": 3} |
| Distance | {"(none)": 370, "spatial": 230} |

Subset breakdown by task and tool (Figs. 8, 9):

| subset | n | r0 maj | r1 maj | DART | right→wrong | wrong→right |
|---|---|---|---|---|---|---|
| no tools (agents agreed) | 1833 | 88.8 | 88.7 | 88.7 | 3 | 1 |
| tools | 805 | 56.1 | 52.9 | 54.4 | 133 | 119 |
| Count | no tools (agents agreed) | 516 | 83.3 | 83.3 | 83.3 | 1 | 1 |
| Count | tool: detector | 239 | 47.3 | 43.5 | 44.8 | 28 | 22 |
| Count | tool: grounder | 16 | 18.8 | 25.0 | 12.5 | 2 | 1 |
| Count | tool: reasoning | 21 | 42.9 | 42.9 | 33.3 | 4 | 2 |
| Count | tool: spatial | 22 | 50.0 | 36.4 | 27.3 | 6 | 1 |
| Count | tools | 272 | 46.0 | 43.0 | 42.6 | 33 | 24 |
| Depth | no tools (agents agreed) | 468 | 93.6 | 93.6 | 93.6 | 0 | 0 |
| Depth | tool: reasoning | 3 | 66.7 | 66.7 | 33.3 | 2 | 1 |
| Depth | tool: spatial | 132 | 63.6 | 47.7 | 44.7 | 40 | 15 |
| Depth | tools | 132 | 63.6 | 47.7 | 44.7 | 40 | 15 |
| Distance | no tools (agents agreed) | 370 | 84.6 | 84.6 | 84.6 | 0 | 0 |
| Distance | tool: spatial | 230 | 64.3 | 59.1 | 63.9 | 36 | 35 |
| Distance | tools | 230 | 64.3 | 59.1 | 63.9 | 36 | 35 |
| Relation | no tools (agents agreed) | 479 | 93.1 | 92.7 | 92.7 | 2 | 0 |
| Relation | tool: spatial | 171 | 55.6 | 64.3 | 67.8 | 24 | 45 |
| Relation | tools | 171 | 55.6 | 64.3 | 67.8 | 24 | 45 |

## RQ1b: items where all three agents agreed on a wrong answer

| task | unanimous wrong | unanimous | % wrong | most-chosen wrong option | % of wrong | option base rate % | binomial p (2-choice tasks) |
|---|---|---|---|---|---|---|---|
| Count | 86 | 516 | 16.7 | (B) | 26.7 | 25.8 | nan |
| Depth | 30 | 468 | 6.4 | (A) | 63.3 | 53.0 | 0.17 |
| Distance | 57 | 370 | 15.4 | (B) | 86.0 | 55.7 | 1.1e-06 |
| Relation | 33 | 479 | 6.9 | (B) | 72.7 | 56.2 | 0.039 |

Count, unanimous wrong: undercount 63, overcount 23 (73% undercount, binomial p = 9.4e-06), median error -1

