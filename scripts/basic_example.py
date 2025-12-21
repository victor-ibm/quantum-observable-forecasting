# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import json
import numpy as np

### Load data
with open("qutip_measurements.json", 'r') as f:
    obj = json.load(f)

measurements = obj["measurements"]["IIIXIIII"]
measurements = np.array(measurements)

### Run animation: forecasting + certification
from forecasting_algorithms import OMP, FISTA, Prony, SDP, DMD, ESPRIT
from anm_certification import ANM_Certification
from animation import Animation

forecasting_algorithm = OMP() # Select algorithm here, i.e., with OMP/FISTA/Prony/SDP/DMD/ESPRIT
certification_algorithm = ANM_Certification() # Load certification algorithm
ani = Animation(forecasting_algorithm, certification_algorithm)
ani.run(measurements)