"""SafetyVision AI - real-time vision safety monitoring.

The package is split into small functional blocks so each one can be
tested and replaced on its own:

* ``video``      - stream ingestion (webcam / RTSP / file) and preprocessing
* ``detection``  - YOLO detector wrapper, label mapping and a light tracker
* ``rules``      - safety policies, zones and the violation rule engine
* ``alerts``     - alert channels (dashboard, log, email, SMS, webhook)
* ``storage``    - database (SQLite / PostgreSQL) and snapshot storage
* ``pipeline``   - glues everything into one per-frame processing loop
"""

__version__ = "1.0.0"
