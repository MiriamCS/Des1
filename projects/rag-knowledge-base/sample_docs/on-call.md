# On-call Handbook

How the engineering on-call rotation works.

## Rotation

Each rotation lasts one week and starts on Tuesday at 11:00 CET, so that a handover never
falls on a weekend. Every rotation has a primary and a secondary engineer. Engineers join the
rotation after their fourth month at the company.

## Response times

A severity 1 incident (customer data at risk or the product fully down) must be acknowledged
within 10 minutes. Severity 2 (a major feature degraded) within 30 minutes. Severity 3 can
wait until the next working day. If the primary does not acknowledge in time, the page
escalates to the secondary automatically.

## Compensation

Being on call is paid at 250 euros per week for the primary and 120 euros for the secondary.
Any incident worked outside normal hours is also given back as time off, hour for hour.

## Postmortems

Every severity 1 and severity 2 incident gets a written postmortem within five working days.
Postmortems are blameless: they describe what the systems and processes allowed to happen,
not who made a mistake. Each one ends with at most three action items, each with an owner.
