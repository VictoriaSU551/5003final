-- Small JOB-light fixture. Only the columns used by query 59 are needed.
CREATE TABLE title (id INTEGER PRIMARY KEY, production_year INTEGER);
CREATE TABLE movie_info (movie_id INTEGER, info_type_id INTEGER);
CREATE TABLE movie_companies (movie_id INTEGER, company_id INTEGER);
CREATE TABLE cast_info (movie_id INTEGER, role_id INTEGER);
CREATE TABLE movie_keyword (movie_id INTEGER, keyword_id INTEGER);

-- Film 1 contributes 1 x 2 x 3 x 2 matches. Film 2 contributes one.
-- Film 3 fails the year filter. Film 4 has no keyword.
INSERT INTO title VALUES (1, 2001), (2, 2015), (3, 2000), (4, 2010);
INSERT INTO movie_info VALUES (1, 16), (1, 7), (2, 16), (3, 16), (4, 16);
INSERT INTO movie_companies VALUES (1, 10), (1, 11), (2, 12), (3, 10), (4, 10);
INSERT INTO cast_info VALUES (1, 2), (1, 2), (1, 2), (1, 1), (2, 2), (3, 2), (4, 2);
INSERT INTO movie_keyword VALUES (1, 5), (1, 6), (2, 7), (3, 7);
