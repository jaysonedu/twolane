# Sample interactions

Synthetic catalog bundled so twolane trains and serves offline.

- `users.csv` — `user_id`, `age_bucket`, `preferred_genres`
- `items.csv` — `item_id`, `title`, `genres`, `year`
- `interactions.csv` — `user_id`, `item_id`, `rating`, `click`, `timestamp`

Titles are original. User choices mix genre taste with a popularity prior. Timestamps increase so a leave-one-out split by time is well-defined.

Regenerate with `python scripts/generate_sample.py` (seed 42).
