#!/bin/bash

echo "开始在当前目录下载并整理实验数据..."

# 1. 下载 WHAM! (High Res)
echo "--- 正在下载 WHAM! High-Res ---"
wget -c https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/high_res_wham.zip
unzip -q high_res_wham.zip && rm high_res_wham.zip

# 2. 下载 OpenSLR 28 (RIRs & Noises)
echo "--- 正在下载 OpenSLR 28 (RIRs) ---"
wget -c https://www.openslr.org/resources/28/rirs_noises.zip
unzip -q rirs_noises.zip && rm rirs_noises.zip

# 3. 下载 DEMAND (48k)
echo "--- 正在下载 DEMAND (常用场景) ---"
# 创建个子目录放 DEMAND 避免文件太乱
mkdir -p DEMAND_48k
cd DEMAND_48k
scenes=("DKITCHEN" "DLIVING" "DWASHING" "OOFFICE" "PCARENA" "PSTATION")
for s in "${scenes[@]}"; do
    wget -c "https://zenodo.org/record/1227121/files/${s}_48k.zip"
    unzip -q "${s}_48k.zip" && rm "${s}_48k.zip"
done
cd ..

# 4. 下载 NoiseX-92
echo "--- 正在下载 NoiseX-92 ---"
git clone https://github.com/speechdnn/Noises.git temp_repo
cp -r temp_repo/NoiseX-92/* .
rm -rf temp_repo

echo "------------------------------------------"
echo "所有数据集已在当前目录准备就绪！"