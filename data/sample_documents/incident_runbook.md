# Incident response runbook
Synthetic Northstar Works enterprise fixture, authored for this project. Not a real incident policy.

## Severity one acknowledgement
A severity-one incident means a customer-facing service is completely unavailable. The on-call engineer must acknowledge severity-one incidents within 15 minutes. The incident commander opens a bridge and assigns a communications lead.

## Severity two acknowledgement
A severity-two incident means a service is degraded but a workaround exists. The on-call engineer must acknowledge severity-two incidents within 60 minutes. The service owner coordinates recovery during business hours.

## Customer updates
During a severity-one incident, the communications lead posts a customer status update every 30 minutes. Each update includes the impact, current mitigation, and time of the next update. Updates are published on the status page.

## Post-incident review
The incident commander schedules a blameless post-incident review within five working days after resolution. The review records the timeline, contributing factors, and corrective actions. Each corrective action has an owner and due date.

## Escalation
If a severity-one incident is not mitigated within 45 minutes, the incident commander escalates to the engineering director. The director decides whether to activate the business continuity plan. Escalation does not reset the acknowledgement timer.

## Maintenance windows
Planned infrastructure maintenance runs on Sundays from 02:00 to 04:00 UTC. Service owners notify customers at least 72 hours in advance. Emergency fixes can bypass the window with incident commander approval.
