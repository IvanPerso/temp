
DATA_PATH="/home/wlgh8749/MSRVTT"
OUTPUT_PATH='/home/wlgh8749/TempMe_mine/log/MSRVTT'
PRETRAINED_PATH='/home/wlgh8749/modules/'
ANNO_PATH="/home/wlgh8749/msrvtt_data/"
# python -m torch.distributed.launch --nproc_per_node=4 /home/wlgh8749/TempMe/main.py 
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 /home/wlgh8749/TempMe_mine/main.py \
  --do_train 1 --workers 8 \
  --anno_path ${ANNO_PATH} --video_path ${DATA_PATH}/videos/all --datatype msrvtt \
  --output_dir ${OUTPUT_PATH} \
  --pretrained_path ${PRETRAINED_PATH} \
  --epochs 10 --batch_size 256 --batch_size_val 256 --merge_mode cos_coattn \
  
