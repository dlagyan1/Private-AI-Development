# BOTB Vision AI

A private, AI-powered Spot-the-Ball analysis system. You upload (or send via
Telegram) the original competition image; the system archives it unchanged,
measures it, analyses it with a multi-stage computer-vision engine plus a Z.ai
GLM vision model, and returns **ranked candidate ball positions** with
confidence, supporting evidence, contradictory evidence and an annotated image.

**Important honesty statement:** every coordinate is an AI estimate with
uncertainty. The system never claims a candidate is the true ball position and
never invents ground truth.

See [docs/](docs/) for security, configuration, deployment and architecture.
