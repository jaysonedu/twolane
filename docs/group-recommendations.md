# Group recommendations

`POST /recommend/group` builds one shared list for two to eight known users.

```json
{"user_ids": [1, 2, 3], "k": 8, "aggregation": "average", "genre": null}
```

Titles any member has watched, hidden, disliked, or marked as preferred are excluded. Every remaining title is scored for each member with the same retrieval and ranker path as `/recommend`. Each member's scores are min-max scaled to `[0, 1]`.

| aggregation | rule |
| --- | --- |
| `average` | Mean member score. |
| `least_misery` | Lowest member score. |
| `most_pleasure` | Highest member score. |
| `fair` | The member with the lowest running total picks their best remaining title. The reported score is the mean. |

Each item lists every member's score and personal rank. The response also reports each member's mean satisfaction and how many picks fall in their personal top `k`. Group requests do not write to recommendation history.

Across 100 random three-user groups on the sample model at k=10 (28.5 shared candidates on average):

| aggregation | mean satisfaction | least satisfied member |
| --- | ---: | ---: |
| average | 0.547 | 0.445 |
| least_misery | 0.469 | 0.384 |
| most_pleasure | 0.520 | 0.415 |
| fair | 0.513 | 0.481 |

Least misery protects against one bad title per slot, which can still leave a member with a low average over the list.
