FROM ep-survey-evals:local
USER root
COPY umriss /opt/umriss
RUN printf '#!/bin/sh\nPYTHONPATH=/opt exec /opt/venv/bin/python -m umriss "$@"\n' > /usr/local/bin/umriss && chmod +x /usr/local/bin/umriss && umriss guide >/dev/null
WORKDIR /study
