"""Writes tests/sample_rows.json: rows in the same shape as sql-create-context,
written by hand for testing (not taken from the real dataset)."""
import json, os

rows = []
teams = ["richmond", "carlton", "geelong", "essendon", "collingwood", "fitzroy", "hawthorn", "melbourne"]
for i, t in enumerate(teams):
    n = i + 7
    ctx = f"CREATE TABLE table_name_{n} (home_team VARCHAR, crowd INTEGER, venue VARCHAR, date VARCHAR)"
    rows.append({"question": f"What venue did {t} play at as the home team?", "context": ctx,
                 "answer": f'SELECT venue FROM table_name_{n} WHERE home_team = "{t}"'})
    rows.append({"question": f"How many games had a crowd larger than {20000 + 1000 * i}?", "context": ctx,
                 "answer": f"SELECT COUNT(*) FROM table_name_{n} WHERE crowd > {20000 + 1000 * i}"})
    rows.append({"question": f"What was the largest crowd when {t} was the home team?", "context": ctx,
                 "answer": f'SELECT MAX(crowd) FROM table_name_{n} WHERE home_team = "{t}"'})
spider = "CREATE TABLE users (id INTEGER, name VARCHAR, credited_amount INTEGER, city VARCHAR); CREATE TABLE orders (order_id INTEGER, user_id INTEGER, total INTEGER)"
rows += [
    {"question": "List the names of users who were credited more than 25000.", "context": spider,
     "answer": "SELECT name FROM users WHERE credited_amount > 25000"},
    {"question": "How many orders did each user place? Show name and count.", "context": spider,
     "answer": "SELECT T1.name, COUNT(*) FROM users AS T1 JOIN orders AS T2 ON T1.id = T2.user_id GROUP BY T1.id"},
    {"question": "Show user names ordered by credited amount from highest to lowest.", "context": spider,
     "answer": "SELECT name FROM users ORDER BY credited_amount DESC"},
    {"question": "Which city has the most users?", "context": spider,
     "answer": "SELECT city FROM users GROUP BY city ORDER BY COUNT(*) DESC LIMIT 1"},
    {"question": "What is the average order total?", "context": spider, "answer": "SELECT AVG(total) FROM orders"},
    {"question": "What is the average order total?", "context": spider, "answer": "SELECT AVG(total) FROM orders"},  # duplicate
    {"question": "Broken row whose SQL does not run", "context": spider, "answer": "SELECT nope FROM missing_table"},
]
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "sample_rows.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=1)
print(len(rows), "rows")
