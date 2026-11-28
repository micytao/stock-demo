# Handy shortcuts for the stock demo. `make <target>`
IMAGE ?= quay.io/YOUR_QUAY_USER/stock-demo-ui
TAG ?= latest
CONTAINER_RUNTIME ?= podman   # or docker

.PHONY: run build push deploy undeploy compile-pipeline rebuild

## Run the Streamlit app locally (predictions disabled until MODEL_URL is set)
run:
	streamlit run app/app.py

## Build the container image
build:
	$(CONTAINER_RUNTIME) build -t $(IMAGE):$(TAG) .

## Push the image to quay.io
push:
	$(CONTAINER_RUNTIME) push $(IMAGE):$(TAG)

## Deploy the app to the current OpenShift project
deploy:
	oc apply -k deploy

## Build a new image on-cluster and roll the app
## (the image trigger does not auto-roll on this cluster - restart needed)
rebuild:
	oc start-build stock-demo-ui --from-dir=. -n user-micyang
	oc rollout restart deployment/stock-demo-ui -n user-micyang
	oc rollout status deployment/stock-demo-ui -n user-micyang

## Remove the app from the cluster
undeploy:
	oc delete -k deploy --ignore-not-found

## Compile the KFP training pipeline → training/stock-training-pipeline.yaml
compile-pipeline:
	python training/pipeline.py
