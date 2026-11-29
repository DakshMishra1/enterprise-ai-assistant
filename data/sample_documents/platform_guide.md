# Platform operations guide
Synthetic Northstar Works enterprise fixture, authored for this project. All systems described are fictional.

## Backup retention
Production database snapshots are taken every six hours and retained for 35 days. Backups are encrypted at rest and stored in a separate failure domain. Platform Engineering owns backup monitoring.

## Recovery targets
The order service has a recovery time objective of two hours and a recovery point objective of six hours. A recovery exercise is performed quarterly. Results are recorded in the resilience register.

## Deployment approvals
Production deployments require one reviewer from the owning service team and a passing automated test suite. Deployments run through the release pipeline. Direct production changes require an incident reference.

## Rollback procedure
If the error rate exceeds two percent for five consecutive minutes after a release, the release owner rolls back to the last healthy version. The rollback uses the release pipeline and is recorded in the change log.

## Log retention
Application logs are retained for 14 days in searchable storage. Audit logs are retained for 365 days. Logs must not contain customer payment details, authentication credentials, or personal access tokens.

## Capacity alerts
The platform alerts when CPU utilization stays above 80 percent for ten minutes. The on-call engineer checks request volume, resource saturation, and recent deployments before changing capacity. Autoscaling changes require a recorded change request.
