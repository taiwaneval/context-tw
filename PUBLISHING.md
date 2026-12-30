# Publishing context-tw

Use [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
Before the first upload, configure a pending publisher on the PyPI account
that should own the project. Use project `context-tw`, owner `taiwaneval`,
repository `context-tw`, workflow `publish.yml`, and environment `pypi`.
No stored PyPI token is needed.

Publish Context-TW before releasing taiwaneval-cli. The workflow stages
the Python sources, license, package metadata and README. Keep the public
data, baseline and example files in the repository. Run the README commands
from a checkout of the matching tag so the relative file paths resolve.

1. Run **PyPI distribution** manually for a build-only rehearsal. Pull
   requests also build and test without uploading to PyPI.
2. Review the source change, licenses and archive contents. After merge,
   publish a stable GitHub Release from the reviewed main commit. Use
   `v1.1.0` for the first release. The tag must match the version in
   `pyproject.toml` with a leading `v`. A tag push alone cannot publish.
3. Compare the release job's SHA-256 sums with the downloaded distributions
   artifact and inspect its contents. Approve the protected `pypi` job
   only for the intended commit. Prereleases skip the upload.
4. Verify the [PyPI project](https://pypi.org/project/context-tw/)
   and test the released version in a fresh Python 3.12 environment.

```sh
python -m pip install 'context-tw==1.1.0'
python -m pip check
context-tw-eval --help
```
