# takaki_2022 (tag TFR, role literature)

PI rules on the unit disk from N. Takaki, G. W. Forbes, J. P. Rolland: Schemes for cubature over the unit disk found via
numerical optimization. J. Comput. Appl. Math. 407 (2022) 114076, <https://doi.org/10.1016/j.cam.2021.114076>
(open access, CC BY 4.0). Degrees 17 to 77 (odd). The files of the online supplement are in `reference_data/takaki_2022`.

Import: `python code/import_disk_takaki.py` replicates the stored segment of each file by its symmetry (six-fold spiral,
fully symmetric, or reflection-symmetric spiral), as in the Matlab routine `readCubatureScheme.m` of the supplement. Nodes and weights are
taken unchanged (15 digits as published). Locked, read-only like all literature rules.
