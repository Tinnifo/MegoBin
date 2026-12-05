# Publishing a release

A release is a numbered copy of MegoBin on [PyPI](https://pypi.org/project/megobin/), the public index where `pip` looks for Python packages. Once a release is there, `pip install megobin` installs it, and a paper can name the number it used. Until the first release that PyPI page does not exist, and the link shows an error page.

`pip` brings the Python part of MegoBin. The outside programs (HMMER, bedtools and the others) still come with pixi, as [installation.md](../02-getting-started/installation.md) describes.

This page is for the person who maintains MegoBin. To use MegoBin you can skip it.

## What a release is

A release has a number, such as `0.1.0`. The number appears in three places:

| What | Where | Example |
|---|---|---|
| the version | `pyproject.toml`, the line `version = "..."` | `0.1.0` |
| the tag, a name that git gives to one commit | the release on GitHub | `v0.1.0`, the number with a `v` in front |
| the two files that `pip` installs from | PyPI | `megobin-0.1.0-py3-none-any.whl` (the wheel) and `megobin-0.1.0.tar.gz` (the source archive) |

The wheel is the ready-built file that `pip` downloads and unpacks. The source archive holds the source files that the wheel is built from.

The word release names two things on this page. The release on GitHub is a page in the repository that you create by hand and that carries the tag. The release on PyPI is the pair of files. You publish the release on GitHub, and that starts `.github/workflows/publish.yml`. A workflow is a list of steps that GitHub runs on its own computers, and GitHub lists this one under the name `package`. It builds the two files from the tagged commit, checks them, and uploads them to PyPI.

A number can be used once. PyPI refuses a second upload under a number that was published before, also after the first upload has been deleted. A mistake in a release is repaired with the next number.

## Set up once: let this repository upload

PyPI has to know that an upload comes from the right place. MegoBin uses PyPI's trusted publishing for that. You tell PyPI once which repository and which workflow may upload the project, and at upload time GitHub proves that the request comes from there. No password and no token is stored anywhere.

On pypi.org, sign in, open "Publishing" in the sidebar of your account, choose GitHub, and fill in the form:

| Field | Value | What it is |
|---|---|---|
| PyPI project name | `megobin` | the name that follows `pip install` |
| Owner | `Tinnifo` | the GitHub account that holds the repository |
| Repository name | `MegoBin` | the repository |
| Workflow name | `publish.yml` | the file name of the workflow, without its folder |
| Environment name | `pypi` | the name under which the upload job in `publish.yml` runs (its line `name: pypi` under `environment:`) |

An environment is a name on GitHub that a job can run under. GitHub creates the environment `pypi` by itself the first time the upload job runs, so nothing has to be set up on GitHub.

Before the first release, PyPI calls this entry a pending publisher. It does not reserve the name `megobin`. Until the first upload someone else can still register a project of that name, and PyPI then cancels the entry, so do not leave a long gap between filling in the form and the first release. With the first upload PyPI creates the project `megobin`, makes the account that filled in the form its owner, and turns the entry into an ordinary publisher. Later releases need no new entry.

## Make a release

For the first release, 0.1.0, steps 1 and 2 are done: `pyproject.toml` says `0.1.0`, and `CHANGES.md` describes what went into it. Start at step 3.

1. Choose the number. It has to be new. A common habit is to raise the last part for repairs (`0.1.1`) and the middle part when something is added or changed (`0.2.0`).
2. In a pull request, set the number in `pyproject.toml` and describe the changes in `CHANGES.md`. Merge it when its checks are green. Two of the checks come from `publish.yml`: `build the package` and `fetch the built files (rehearsal)`. They do what a release does, with two exceptions that need a real release: comparing the tag with the number, and the upload.
3. Open <https://github.com/Tinnifo/MegoBin/releases/new>. The same page is reached from the repository page through "Releases" and then "Draft a new release".
4. Open "Choose a tag", type the tag, and click "Create new tag". The tag is `v` followed by the number in `pyproject.toml`, for example `v0.1.0`. Leave "Target" on `main`.
5. Type a title, for example `v0.1.0`. Describe the release, or click "Generate release notes".
6. Click "Publish release".

## Watch it arrive

The "Actions" tab of the repository lists a new run of the workflow `package`. Click the run to see its jobs, and click a job to see its steps. A release run has three jobs:

| Job | What happens on a release |
|---|---|
| `build the package` | Runs first and takes a few minutes. It compares the tag with the number, builds the two files, installs the wheel and tries it. |
| `upload to PyPI` | Runs when the build is green and sends the two files to PyPI. |
| `fetch the built files (rehearsal)` | Is skipped. It belongs to pull requests, where it stands in for the upload. |

When the first two are green, the release is on <https://pypi.org/project/megobin/>. The page shows the README with the pipeline picture.

To check that the release installs, put it into a new, empty Python environment and start the test run. The commands are for a terminal on a Mac or on Linux. They need Python 3.11 or newer, and `python3 --version` shows yours.

```bash
python3 -m venv /tmp/megobin-check                     # a new, empty environment
/tmp/megobin-check/bin/pip install megobin==0.1.0      # downloads PyTorch too, so it takes a few minutes
/tmp/megobin-check/bin/python -m megobin.testrun       # about a minute
```

The test run bins a made-up dataset and ends with the line `Test run passed.` Before that line it lists the outside programs it looks for. `pip` installs Python packages only, so the list shows `hmmsearch` (a program of HMMER) and `bedtools` as `MISSING` unless they are on the computer already. That is expected after a `pip` install and does not fail the test run. The complete install, with those programs, is the one in [installation.md](../02-getting-started/installation.md).

## When something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| No run of `package` appears under "Actions" | Most likely the release was saved as a draft, and a draft does not start the workflow. | Open the draft under "Releases" and click "Publish release". |
| The run stops at the step "The tag of the release has to be v + the version in pyproject.toml" | The tag and the number in `pyproject.toml` disagree, for example the tag is `0.1.0` where it has to be `v0.1.0`. Nothing was uploaded, so the number is still free. | Delete the release on GitHub: under "Releases", click the bin icon next to it, then "Delete this release". Its tag stays behind, so delete that as well. In a terminal in the MegoBin folder, `git push origin --delete 0.1.0` removes the tag `0.1.0` from GitHub. A tag can also be deleted in the browser, from the "Tags" tab next to "Releases". If the number in `pyproject.toml` was the wrong one, correct it in a pull request. Then start again at step 3. |
| `upload to PyPI` fails, and the message names the publisher, for example `invalid-publisher` | PyPI did not recognise where the upload came from, because the entry on pypi.org and this repository disagree. Nothing was uploaded. | Compare the five values in the form table above with the entry on pypi.org. Before the first upload the entry is under "Publishing" in the sidebar of your account, afterwards under "Publishing" in the settings of the project. An entry cannot be edited, so remove a wrong one and add it again. On the side of the repository, the values are the file name `publish.yml` and the line `name: pypi` under `environment:` in that file. Then open the failed run and choose "Re-run failed jobs" in its "Re-run jobs" menu. |
| The release is on PyPI and has a mistake | It cannot be replaced. | Repair the mistake and release the next number. You can also yank the faulty release. It stays on PyPI, and `pip` passes over it unless someone asks for exactly that number. On <https://pypi.org/manage/project/megobin/releases/>, click "Options" next to the release, then "Yank". |

## What goes into the package

The wheel holds the `megobin` package with its config files and the marker gene file (`megobin/utils/marker.hmm`), and the two license files. `LICENSE` is the MIT license of MegoBin. `THIRD_PARTY_NOTICES.md` carries the licenses of the code that MegoBin took from SemiBin and from python-atomicwrites. A file that is adapted from another project names its source in its first lines, and a test checks that each such file is listed in the notices.

The source archive holds the files of the repository except two folders. `MANIFEST.in`, the file that tells the build what to leave out, names them. `msc/` holds the pictures of the README and `msc/reference/UG.utils.py`, a reference file from the UncertainGen authors. No license file was found in the repository it comes from, so a release does not pass it on. `markers/` holds a stored output of `hmmsearch`. It is not the marker gene file, which is in the package.

The page on pypi.org is the README. `setup.py`, a small script that runs while the package is built, turns the README's relative links into full addresses on GitHub at the tag of the release, because a link such as `docs/...` leads nowhere on pypi.org. pypi.org does not store the picture. It loads the picture from GitHub, from the tagged commit. So leave the tag of a published release in place: the links and the picture on its pypi.org page lead to it.

The README shows `msc/pipeline.png`, and the page on pypi.org shows `msc/pipeline_1680.png`, a smaller copy of it. When you replace `msc/pipeline.png`, make the copy again and commit both files. The command for that is `pixi run small-picture`, typed in the MegoBin folder (pixi is the program that installs MegoBin's environment, see [installation.md](../02-getting-started/installation.md)). Until the copy is made again, a test in `tests/test_packaging.py` fails, in the checks of the pull request and in `pixi run test`.
