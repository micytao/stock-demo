# Streamlit UI for the stock demo, on a Red Hat Universal Base Image.
#
# Build:  podman build -t quay.io/<you>/stock-demo-ui:latest .
# Push:   podman push quay.io/<you>/stock-demo-ui:latest
#
# Runs as a non-root user (uid 1001) so it works on OpenShift's
# arbitrary-UID security policy out of the box.

FROM registry.access.redhat.com/ubi9/python-311:latest

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/app-root/src

USER root
COPY app/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && chmod -R g=u /opt/app-root
USER 1001

COPY app/ ./app/
COPY common/ ./common/

ENV PYTHONPATH=/opt/app-root/src \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
