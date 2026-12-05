-- Equivalent count for zero-based JOB-light query 59.
WITH info AS (
    SELECT movie_id, COUNT(*) AS n FROM movie_info WHERE info_type_id = 16 GROUP BY movie_id
), companies AS (
    SELECT movie_id, COUNT(*) AS n FROM movie_companies GROUP BY movie_id
), actors AS (
    SELECT movie_id, COUNT(*) AS n FROM cast_info WHERE role_id = 2 GROUP BY movie_id
), keywords AS (
    SELECT movie_id, COUNT(*) AS n FROM movie_keyword GROUP BY movie_id
)
SELECT COALESCE(SUM(info.n * companies.n * actors.n * keywords.n), 0)
FROM title AS t
JOIN info ON info.movie_id = t.id
JOIN companies ON companies.movie_id = t.id
JOIN actors ON actors.movie_id = t.id
JOIN keywords ON keywords.movie_id = t.id
WHERE t.production_year > 2000;
