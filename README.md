# Quantum Observable Forecasting and Certification

This repository contains the forecasting and certification algorithms used in the paper: *Forecasting Quantum Observables: A Compressed Sensing Approach with Performance Guarantees. https://arxiv.org/pdf/2510.14897*

## How to run the code
Create virtual environment and install package locally:
```bash
python -m venv myenv 
source myenv/bin/activate
pip install -e . 
```

The following is a minimal script to run the code using the measurements in 
```python
import json
import numpy as np

### Load data
file = "qutip_measurements.json"

with open(file, 'r') as f:
    obj = json.load(f)

measurements = obj["measurements"]["IIIXIIII"]
measurements  = np.array(measurements)

### Run animation: forecasting + certification
from forecasting_algorithms import OMP, FISTA, Prony, SDP, DMD
from anm_certification import ANM_Certification
from animation import Animation

forecasting_algorithm = OMP()
certification_algorithm = ANM_Certification()

ani = Animation(forecasting_algorithm, certification_algorithm)
ani.run(measurements)
```

The script generates an animation showing how the forecasting and certification algorithm as the number of measurements used increases. 
![alt text](scripts/animation_example.png)


## License

This project uses two different licenses:

- Apache 2.0 for all code.
- CC BY 4.0 for instances and raw data.


## Contributors and acknowledgements

This work is a collaboration between IBM Quantum and the University of Navarra. 

This work has been supported by the BasQ strategy of the Department of Science, Universities, and Innovation of the Basque Government through the *Extrapolation of Von Neumann Dynamics beyond the reach of current Utility Scale Devices (VNDExUSD)* project.




