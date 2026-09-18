from __future__ import annotations

from pathlib import Path

from .database import connect


def create_sample_database(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;

            DROP TABLE IF EXISTS order_items;
            DROP TABLE IF EXISTS orders;
            DROP TABLE IF EXISTS products;
            DROP TABLE IF EXISTS customers;
            DROP TABLE IF EXISTS employees;
            DROP TABLE IF EXISTS departments;

            CREATE TABLE departments (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                budget REAL NOT NULL
            );

            CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                department_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                salary REAL NOT NULL,
                hire_date TEXT NOT NULL,
                FOREIGN KEY (department_id) REFERENCES departments(id)
            );

            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                region TEXT NOT NULL,
                segment TEXT NOT NULL
            );

            CREATE TABLE products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_price REAL NOT NULL
            );

            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_date TEXT NOT NULL,
                status TEXT NOT NULL,
                total_amount REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(id)
            );

            CREATE TABLE order_items (
                id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(id),
                FOREIGN KEY (product_id) REFERENCES products(id)
            );
            """
        )

        conn.executemany(
            "INSERT INTO departments (id, name, budget) VALUES (?, ?, ?)",
            [
                (1, "Engineering", 1250000),
                (2, "Sales", 820000),
                (3, "Marketing", 430000),
                (4, "Finance", 510000),
                (5, "Operations", 620000),
            ],
        )
        conn.executemany(
            """
            INSERT INTO employees (id, name, department_id, title, salary, hire_date)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (1, "Aarav Mehta", 1, "Staff Engineer", 182000, "2020-02-14"),
                (2, "Priya Shah", 1, "Data Engineer", 146000, "2021-07-01"),
                (3, "Noah Carter", 1, "ML Engineer", 158000, "2022-04-18"),
                (4, "Mia Brooks", 2, "Account Executive", 118000, "2019-11-03"),
                (5, "Liam Walker", 2, "Sales Manager", 132000, "2018-05-21"),
                (6, "Isha Nair", 3, "Growth Lead", 121000, "2020-09-09"),
                (7, "Ethan Kim", 4, "Controller", 139000, "2017-01-30"),
                (8, "Sara Ali", 5, "Ops Analyst", 98000, "2023-03-12"),
            ],
        )
        conn.executemany(
            "INSERT INTO customers (id, name, region, segment) VALUES (?, ?, ?, ?)",
            [
                (1, "Northwind Labs", "North America", "Enterprise"),
                (2, "Blue Ocean Retail", "Europe", "Mid Market"),
                (3, "Sakura Health", "Asia Pacific", "Enterprise"),
                (4, "Summit Foods", "North America", "SMB"),
                (5, "GreenGrid Energy", "Europe", "Enterprise"),
            ],
        )
        conn.executemany(
            "INSERT INTO products (id, name, category, unit_price) VALUES (?, ?, ?, ?)",
            [
                (1, "Analytics Platform", "Software", 12000),
                (2, "Data Connector", "Software", 3500),
                (3, "Premium Support", "Service", 7000),
                (4, "Implementation Package", "Service", 15000),
            ],
        )
        conn.executemany(
            """
            INSERT INTO orders (id, customer_id, order_date, status, total_amount)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (1, 1, "2026-01-15", "paid", 27000),
                (2, 2, "2026-02-02", "paid", 15500),
                (3, 3, "2026-02-25", "open", 39000),
                (4, 4, "2026-03-08", "paid", 10500),
                (5, 5, "2026-04-12", "paid", 46000),
                (6, 1, "2026-05-19", "open", 22000),
            ],
        )
        conn.executemany(
            """
            INSERT INTO order_items (id, order_id, product_id, quantity, unit_price)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (1, 1, 1, 1, 12000),
                (2, 1, 4, 1, 15000),
                (3, 2, 2, 1, 3500),
                (4, 2, 1, 1, 12000),
                (5, 3, 1, 2, 12000),
                (6, 3, 3, 1, 7000),
                (7, 3, 2, 2, 3500),
                (8, 4, 2, 1, 3500),
                (9, 4, 3, 1, 7000),
                (10, 5, 4, 2, 15000),
                (11, 5, 1, 1, 12000),
                (12, 5, 2, 1, 3500),
                (13, 6, 1, 1, 12000),
                (14, 6, 3, 1, 7000),
                (15, 6, 2, 1, 3500),
            ],
        )
        conn.commit()
