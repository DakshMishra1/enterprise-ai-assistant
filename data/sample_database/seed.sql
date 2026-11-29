-- Original synthetic Northstar Works fixtures; CC0-1.0. All records are fictional.
CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY, department_id INTEGER NOT NULL REFERENCES departments(id),
    priority TEXT NOT NULL CHECK(priority IN ('critical','high','normal','low')),
    status TEXT NOT NULL CHECK(status IN ('open','resolved','closed')),
    first_response_minutes INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory (
    sku TEXT PRIMARY KEY, name TEXT NOT NULL, available INTEGER NOT NULL,
    reserved INTEGER NOT NULL, reorder_threshold INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY, service TEXT NOT NULL, severity INTEGER NOT NULL,
    status TEXT NOT NULL, duration_minutes INTEGER NOT NULL
);
INSERT OR IGNORE INTO departments VALUES (1,'Engineering'),(2,'Customer Support'),(3,'Finance');
INSERT OR IGNORE INTO tickets VALUES
(1001,1,'critical','open',12,'2026-01-05'),
(1002,2,'high','open',45,'2026-01-06'),
(1003,2,'normal','resolved',120,'2026-01-07'),
(1004,3,'low','closed',240,'2026-01-08'),
(1005,1,'critical','resolved',20,'2026-01-09'),
(1006,2,'normal','open',90,'2026-01-10'),
(1007,1,'high','open',55,'2026-01-11'),
(1008,3,'normal','resolved',180,'2026-01-12'),
(1009,2,'critical','open',8,'2026-01-13'),
(1010,1,'low','closed',300,'2026-01-14'),
(1011,3,'high','open',70,'2026-01-15'),
(1012,2,'normal','closed',210,'2026-01-16');
INSERT OR IGNORE INTO inventory VALUES
('LAP-STD','Standard laptop',8,3,12),
('MON-27','27 inch monitor',18,2,10),
('DOCK-USBC','USB-C dock',6,1,8),
('HEAD-USB','USB headset',30,4,15);
INSERT OR IGNORE INTO incidents VALUES
(201,'order-service',1,'resolved',75),
(202,'identity-service',2,'resolved',110),
(203,'order-service',2,'open',35),
(204,'reporting-service',3,'resolved',50),
(205,'billing-service',1,'resolved',40);
