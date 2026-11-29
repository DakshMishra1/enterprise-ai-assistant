# Service impact classification
Original synthetic Northstar Works evaluation document; CC0-1.0. Current on 1 November 2026.

## Complete service loss
A complete outage of a customer-facing production service is severity one, even if only one customer has reported it. The classification reflects service impact rather than the number of messages in the support queue. An incident is not downgraded solely because the support ticket count is small.

## Degraded service
A degraded customer-facing service with an effective workaround is severity two. The incident commander rechecks severity if the workaround stops working. Severity is separate from a support customer's subscription tier; premium coverage does not automatically turn a partial degradation into a complete service outage.
