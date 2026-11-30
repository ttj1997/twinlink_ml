"""Cases 1 and 2 of the partner workbook over the size ratio of the two lines.

Study ``docs/NN_case_size.md`` (number assigned at merge). Befund 121 found its rule for the
choice between cases 1 and 2 with the dry-air flows of the workbook; Befund 133 reported a
generalised rule as a post-hoc hypothesis. Here the size ratio of the lines is a ninth input, the
circuits grow with their lines, and the rules are scored on an own test stream:

* :mod:`.config` -- the study settings of ``conf/case_size/case_size.yaml`` (box, ties and
  admissibility are those of the case-ranking study),
* :mod:`.design` -- the nine-dimensional Sobol design and the flows of a point,
* :mod:`.study` -- evaluation of the units of the run with the evaluator of Befund 121, the
  controls, the arrays of the artifact,
* :mod:`.rules` -- the generalised rule, the worded rule of Befund 121, the closed-form estimate,
  hit rates and the cost of a rule,
* :mod:`.analysis` -- the pre-registered readings and the reported numbers.
"""

from .config import CaseSizeConfig, load_config

__all__ = ["CaseSizeConfig", "load_config"]
