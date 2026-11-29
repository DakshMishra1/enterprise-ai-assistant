# Production database backup operations
Original synthetic Northstar Works evaluation document; CC0-1.0. Current on 1 November 2026.

## Operational snapshots
Production database snapshots are created every four hours and kept for 30 days. This operational restore window supports service recovery. It does not meet the separate financial record archival requirement, and the multi-year archive schedule must not be interpreted as the retention period for every database snapshot.

## Backup verification
Platform Engineering verifies a sample database restoration every month. A successful copy operation alone is not a successful restoration. The check records backup identity, restoration duration, and any integrity errors, while service-specific recovery exercises remain the responsibility of the owning service team.
