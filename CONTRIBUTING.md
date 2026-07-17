# Contributing

Bug reports, labeled evaluation fixtures, segmentation improvements, and focused pull requests are welcome.

1. Fork the repository and create a branch from `main`.
2. Use Python 3.10+ and install with `pip install -e ".[web]"`.
3. Run `python -m unittest discover -s tests -v`.
4. Add tests for dark/light backgrounds and touching objects when changing segmentation.
5. Report count accuracy and mask IoU/precision/recall when making performance claims.

Do not commit identifiable personal images, secrets, or third-party data without a compatible license and documented provenance.
