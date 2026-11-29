# Log storage and investigation guide
Original synthetic Northstar Works evaluation document; CC0-1.0. Current on 1 November 2026.

## Searchable investigation window
Audit logs remain immediately searchable for 90 days, then move to archival storage until a total age of 365 days. A log older than the searchable window has not necessarily been deleted. Investigators request archive retrieval rather than assuming that a failed interactive search proves no event occurred.

## Application log window
Ordinary application logs are retained for 14 days. The audit log's 365-day total retention must not be applied to ordinary debug logs. Applications must omit authentication material and customer payment details from both log types; a longer retention period does not authorize recording more sensitive content.
