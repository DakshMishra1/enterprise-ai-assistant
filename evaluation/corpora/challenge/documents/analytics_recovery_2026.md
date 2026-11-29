# Analytics platform resilience profile
Original synthetic Northstar Works evaluation document; CC0-1.0. Current on 1 November 2026. Scope: internal analytics reporting platform.

## Analytics recovery objectives
The internal analytics platform has a recovery time objective of eight hours and a recovery point objective of 24 hours. These limits apply to reports and warehouse refreshes, not customer order processing. A delayed analytics dashboard does not change the production order service's stricter recovery obligations.

## Analytics restore exercises
The analytics team tests restoration twice a year. It checks that warehouse metadata and scheduled report definitions can be reconstructed. The exercise is independent of the order service's quarterly test and must not be reported as evidence that the customer-facing order service met its recovery objectives.
