# Order processing resilience profile
Original synthetic Northstar Works evaluation document; CC0-1.0. Current on 1 November 2026. Scope: production order service.

## Order recovery objectives
The production order service must be restored within 90 minutes, and its tolerated data-loss window is four hours. These are the order service recovery time objective and recovery point objective respectively. The analytics platform has different objectives; its more relaxed recovery profile must not be used for order processing.

## Order recovery exercises
The order service team performs a restoration exercise every quarter. An exercise must demonstrate recovery from an actual backup and record the age of the recovered data. Successful replication alone does not prove that the backup can be restored, and the team must document any missed recovery objective.
