# CloudScale API — Technical & Policy Documentation

**Last Updated:** January 2026 | **Document Version:** v1.0

CloudScale API is a managed REST API platform for scalable data ingestion and webhook orchestration.

## Pricing Tiers

- **Free:** $0/month, up to 60 requests/min, and 1 active API key.
- **Pro:** $49/month, up to 600 requests/min, and 10 active API keys.
- **Enterprise:** $499/month, up to 5,000 requests/min, and unlimited active API keys.

All paid plans are billed monthly in USD via major credit card or ACH bank transfer. Requests exceeding a tier's rate limit receive an HTTP `429 Too Many Requests` response.

## Refund Policy

First-time Pro and Enterprise subscribers may request a full refund within **14 calendar days** of the initial billing date, provided the account has sent fewer than 50,000 total API requests during that period. Refund requests must be emailed to `billing@cloudscale.example` and are limited to one refund per organization.

No prorated refunds are issued after the 14-day window or for mid-cycle downgrades; cancelled subscriptions remain active until the end of the current billing period. Mid-cycle **upgrades** take effect immediately and are charged a prorated difference for the remaining days in the billing cycle.

## SLA Uptime & Service Credits

- **Free:** Best-effort availability with no SLA uptime guarantee and 0% service credits.
- **Pro:** **99.9%** monthly uptime guarantee. Credits: **10%** for 99.0%–99.89% uptime; **25%** below 99.0%.
- **Enterprise:** **99.99%** monthly uptime guarantee. Credits: **15%** for 99.5%–99.98% uptime; **30%** for 99.0%–99.49%; **50%** below 99.0%.

Scheduled maintenance announced at least 48 hours in advance is excluded from SLA calculations. Eligible credits must be requested within 30 calendar days after the affected month ends and are applied to the next invoice (not redeemable for cash).

## Security, Data Retention & Compliance

All customer data is encrypted at rest using **AES-256** and in transit using **TLS 1.3** (TLS 1.2 and earlier are disabled). CloudScale API maintains an active **SOC 2 Type II** certification, audited annually by an independent third-party assessor.

API request and error logs are retained for **7 days** (Free), **30 days** (Pro), and **365 days** (Enterprise). Following account deletion, all customer data and backups are permanently purged within **30 calendar days**.

## Support Response Times

- **Free:** Community forum access only; no guaranteed response time.
- **Pro:** Email support (`support@cloudscale.example`) within **24 hours** on business days (Monday–Friday, 09:00–17:00 UTC).
- **Enterprise:** Dedicated Slack channel and priority email, **24/7**, with a **1-hour** initial response for critical (P1) outages and **4 hours** for standard (P2/P3) inquiries.

## API Deprecation Policy

Generally Available (GA) endpoints and breaking API versions receive a minimum **180-day (6-month)** advance deprecation notice before retirement. Beta endpoints receive a **30-day** notice. All deprecation notices are sent to account administrators by email and posted in the developer changelog with a migration guide.
