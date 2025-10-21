## Build
docker build -t ajp_cnn .

## Run
docker run --rm -it --shm-size=2g --gpus all -v `${PWD}:/app` ajp_cnn python3.11 AJP_ResNets.py

