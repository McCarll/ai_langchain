-- Seed data for CityPark Central (SQLite dialect).
-- Idempotent: every row has a fixed primary key and uses INSERT OR IGNORE.
-- The schema itself is created by SQLAlchemy (parking_bot.db.models).

-- Prices (EUR). Hourly rate per started hour, capped at the daily rate per 24 h.
INSERT OR IGNORE INTO prices (space_type, hourly, daily, currency) VALUES
  ('standard', 3.50, 28.00, 'EUR'),
  ('ev',       4.50, 36.00, 'EUR'),
  ('disabled', 2.00, 16.00, 'EUR');

-- Opening hours; day_of_week: 0 = Monday ... 6 = Sunday.
INSERT OR IGNORE INTO working_hours (day_of_week, open_time, close_time) VALUES
  (0, '06:00:00', '23:00:00'),
  (1, '06:00:00', '23:00:00'),
  (2, '06:00:00', '23:00:00'),
  (3, '06:00:00', '23:00:00'),
  (4, '06:00:00', '23:59:00'),
  (5, '07:00:00', '23:59:00'),
  (6, '08:00:00', '21:00:00');

-- 31 spaces: 24 standard (B1 + L1), 4 EV and 3 accessible on level G.
-- is_available = 0 marks a space that is out of service (maintenance).
INSERT OR IGNORE INTO spaces (id, level, type, is_available) VALUES
  ('B1-01', 'B1', 'standard', 1),
  ('B1-02', 'B1', 'standard', 1),
  ('B1-03', 'B1', 'standard', 1),
  ('B1-04', 'B1', 'standard', 1),
  ('B1-05', 'B1', 'standard', 1),
  ('B1-06', 'B1', 'standard', 1),
  ('B1-07', 'B1', 'standard', 1),
  ('B1-08', 'B1', 'standard', 1),
  ('B1-09', 'B1', 'standard', 1),
  ('B1-10', 'B1', 'standard', 1),
  ('B1-11', 'B1', 'standard', 1),
  ('B1-12', 'B1', 'standard', 0),
  ('L1-01', 'L1', 'standard', 1),
  ('L1-02', 'L1', 'standard', 1),
  ('L1-03', 'L1', 'standard', 1),
  ('L1-04', 'L1', 'standard', 1),
  ('L1-05', 'L1', 'standard', 1),
  ('L1-06', 'L1', 'standard', 1),
  ('L1-07', 'L1', 'standard', 1),
  ('L1-08', 'L1', 'standard', 1),
  ('L1-09', 'L1', 'standard', 1),
  ('L1-10', 'L1', 'standard', 1),
  ('L1-11', 'L1', 'standard', 1),
  ('L1-12', 'L1', 'standard', 1),
  ('G-EV1', 'G', 'ev', 1),
  ('G-EV2', 'G', 'ev', 1),
  ('G-EV3', 'G', 'ev', 1),
  ('G-EV4', 'G', 'ev', 1),
  ('G-D1', 'G', 'disabled', 1),
  ('G-D2', 'G', 'disabled', 1),
  ('G-D3', 'G', 'disabled', 1);

-- Demo reservations of other (fictional) customers are not seeded here: they are
-- placed relative to the car park's local date on every start by
-- parking_bot.db.session.refresh_demo_reservations, so the demo never goes stale.
