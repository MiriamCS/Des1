# Database notes

Things I keep forgetting about Postgres. #postgres #learning

## Indexes

A partial index only covers rows matching its WHERE clause, which keeps it small when most
queries filter on the same condition.

## Open questions

- When is a GIN index better than a GiST index for full-text search?
