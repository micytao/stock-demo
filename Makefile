# Handy shortcuts for the stock demo. `make <target>`
IMAGE ?= quay.io/YOUR_QUAY_USER/stock-demo-ui
TAG ?= latest
CONTAINER_RUNTIME ?= podman   # or docker

.PHONY: run build push deploy undeploy compile-pipeline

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

## Remove the app from the cluster
undeploy:
	oc delete -k deploy --ignore-not-found

## Compile the KFP training pipeline → training/stock-training-pipeline.yaml
compile-pipeline:
	python training/pipeline.py
