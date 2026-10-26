"""Validation rules shared by the code that uses a value and the UI that collects it.

Each pattern is checked twice: on the server, where the value is used, and in
the browser, by ``st.text_input(validate=...)`` on the Settings page, so a bad
value is refused before it is saved rather than when a job fails. One copy keeps
the two from drifting apart.

The browser runs these as JavaScript regular expressions, which reject some
syntax Python accepts: inside a character class, ``-``, ``/``, ``{`` and ``}``
must be escaped. The patterns below are written to mean the same in both;
``tests/e2e`` checks that the browser accepts them.
"""

from __future__ import annotations

# SSH host and user, as accepted by src.tools.hpc.validate_hostname and
# validate_username before a connection is opened.
HOSTNAME_PATTERN = r"^[a-zA-Z0-9]([a-zA-Z0-9\-\.]*[a-zA-Z0-9])?$"
HOSTNAME_MESSAGE = "Letters, digits, dots and hyphens only, e.g. euler.ethz.ch."
USERNAME_PATTERN = r"^[a-zA-Z0-9_\-]+$"
USERNAME_MESSAGE = "Letters, digits, underscores and hyphens only."

# A W&B entity or project name. src.tools.engiopt checks entities against it
# before writing them into a job script.
WANDB_NAME_PATTERN = r"^[A-Za-z0-9_.\-]+$"
WANDB_NAME_MESSAGE = "Letters, digits, dots, underscores and hyphens only."

# Cluster paths, by how src.tools.engiopt writes them into the SLURM script.
#
# Unquoted (`source {venv}/bin/activate`, `cd {project}`): the shell expands
# `~` and `$VARIABLE`, but a space or shell symbol would split or break the line.
UNQUOTED_PATH_PATTERN = r"^[~\/$][\w.~\/$\-\{\}]*$"
UNQUOTED_PATH_MESSAGE = (
    "Start with /, ~ or a $VARIABLE; letters, digits and . _ - / only, no spaces."
)
# Double-quoted (`mkdir -p "{logs_dir}"`, `export HF_HOME="{hf_home}"`): spaces
# are safe, but `~` is not expanded inside quotes, so `~/logs` would create a
# directory literally named `~`. Use $HOME instead.
QUOTED_PATH_PATTERN = r"^[\/$][\w.~\/$\-\{\} ]*$"
QUOTED_PATH_MESSAGE = (
    "Start with / or a $VARIABLE such as $SCRATCH or $HOME. "
    "~ is not expanded in this path."
)
