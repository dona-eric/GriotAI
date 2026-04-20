FROM python:3-12.slim

WORKDIR griot-ai/


COPY ..

RUN pip install -r --no-cache requirements.txt
