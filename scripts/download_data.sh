#!/usr/bin/env bash
# 无参数下载并审核 TinyBrain 和中文增量；--sft 只下载多任务 SFT 所需原始文件。
set -euo pipefail

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

usage() {
    printf '%s\n' 'bash scripts/download_data.sh          下载预训练及配套数据、排重并生成中文增量' \
                   'bash scripts/download_data.sh --sft    下载并校验多任务 SFT 公开训练语料及留出文件' \
                   'bash scripts/download_data.sh --sft-public    下载专项 SFT 补充语料' \
                   'bash scripts/download_data.sh --sft-comparison    下载多轮训练和独立评测所需公开记录' \
                   'bash scripts/download_data.sh --sft-posttrain     下载 MiniMind 和 TinyBrain 后训练补充语料' \
                   'bash scripts/download_data.sh --dpo    下载并校验 MiniMind 和 COIG-P 中文偏好数据' \
                   'bash scripts/download_data.sh --rl    下载多任务强化学习训练分区和排重所需文件' \
                   'bash scripts/download_data.sh --distill    下载教师、工具调用、跨工具计算、澄清对话与独立评测数据'
}

case "$#:${1:-}" in
    0:) profile=pretrain ;;
    1:--dpo)
        cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
        exec python -B -m src.alignment.dpo.data --download ;;
    1:--sft) profile=sft ;;
    1:--sft-public) profile=sft-public ;;
    1:--sft-comparison) profile=sft-comparison ;;
    1:--sft-posttrain) profile=sft-posttrain ;;
    1:--rl) profile=rl ;;
    1:--distill) profile=distill ;;
    1:--help|1:-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
TINYBRAIN=https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset/resolve/19e078f12b094ea3d38ceabbdff33fb7e9d4e537
RAW=data/raw
LOCK_FILE=

# 每行是项目内目标路径、字节数、SHA-256、固定版本 URL；末列可写同一份文件的备用地址。
FILES=(
    "$RAW/sft_small.parquet|344072663|704cca88937bd2326897bf6d5df8542def1fe41ad518ce128b377ede5e9a71d8|$TINYBRAIN/posttrain/sft_small.parquet"
    "$RAW/sft_heldout.parquet|3077275|a67c6424ea9c43fc466d4d249b270e1f3b9a98144aa882cb1769b8bcf4eef1f0|$TINYBRAIN/posttrain/sft_heldout.parquet"
    "$RAW/eval_tasks.parquet|478000|d78b9105a59428b4d3b97df78ea2f4ce4ea10eafbdb7a02a03a6c708637b07b8|$TINYBRAIN/posttrain/eval_tasks.parquet"
)
APE210K=52c52ebb517fdcd3dc69e908cc45f8bb0a121094
if [[ $profile == distill ]]; then
    teacher=Qwen3-4B-Instruct-2507
    base="https://www.modelscope.cn/models/Qwen/$teacher/resolve/2de2439ea21be1dc5cb21f22f88af07e43393cbb"
    mirror="https://hf-mirror.com/Qwen/$teacher/resolve/cdbee75f17c01a7cc42f958dc650907174af0554"
    FILES=()
    while IFS='|' read -r name bytes digest; do
        FILES+=("outputs/teachers/$teacher/$name|$bytes|$digest|$base/$name|$mirror/$name")
    done < "$PROJECT_ROOT/src/distillation/teacher.files"
    APE=MU-NLPC/Calc-ape210k/resolve/5142d8cea9154be7f1825c3956b176bea8270d68/original-splits/train-00000-of-00001-94f3143b81911768.parquet
    UNITS=deepmind/math_dataset/resolve/1735887a7bc6267d42ad58da8454ced5227db17c/measurement__conversion/train/0000.parquet
    GLAIVE=llamafactory/glaive_toolcall_zh/resolve/12cc99d1f129825c475d7df04a169b6d7468a518/glaive_toolcall_zh_1k.json
    FILES+=(
        "$RAW/distill_xlam.json|96116570|4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6|https://www.modelscope.cn/datasets/AI-ModelScope/xlam-function-calling-60k/resolve/5abf355b827fe457fa778e4a0991d03088399050/xlam_function_calling_60k.json"
        "$RAW/distill_toolace.json|37154735|ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e|https://hf-mirror.com/datasets/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json?download=true|https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json"
        "$RAW/risawoz_dst.zip|7416644|c149447ec9f9bd12d4f0d7e979161f5a1140c51ae68223451c25c7cad1a0d2cb|https://raw.githubusercontent.com/terryqj0107/RiSAWOZ/1e2d3be2b25a0540519db1664a172d85ddd62b29/RiSAWOZ-data/task2-data-DST.zip"
        "$RAW/math23k_train.json|8357959|1d39158aa46dbe6a84b06c5e81dc42bf67435ec7acd93f579202fc318b189322|https://raw.githubusercontent.com/SCNU203/Math23k/b1135a5dddc77bcc30b4e8b021b25c68d6e15dea/math23k_train.json"
        "$RAW/distill_glaive_zh.json|2378465|119fcf1d2b45f4885021c19447bf507ad270b99acf3a866e43aeefdcaacc5790|https://hf-mirror.com/datasets/$GLAIVE|https://huggingface.co/datasets/$GLAIVE"
        "$RAW/distill_conversion.parquet|56890875|10b13652530db11c874536d899b151b19699ef46dc57639b880bee505bacb083|https://hf-mirror.com/datasets/$UNITS?download=true|https://huggingface.co/datasets/$UNITS"
        "$RAW/minimind_agent_rl_math.jsonl|18372683|5f2f6f8e90d8d5c698561b7540ec8b4bc8cb0a568e329cd4e7fc4d378ccd60cb|https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/74aad49fa4443e7ed640d44bc4e9c7d1fe71ada5/agent_rl_math.jsonl|https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/agent_rl_math.jsonl"
        "$RAW/sft_t2t.jsonl|14096018369|b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79|https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/74aad49fa4443e7ed640d44bc4e9c7d1fe71ada5/sft_t2t.jsonl|https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/sft_t2t.jsonl"
        "$RAW/rl_ape_train.parquet|49628748|09f4fb7a2f86b1eb28750f7c61dbdac739aa21b07550278dae3fa087a687ca5b|https://hf-mirror.com/datasets/$APE?download=true|https://huggingface.co/datasets/$APE"
    )
elif [[ $profile == rl ]]; then
    HF=https://hf-mirror.com/datasets
    ORIGIN=https://huggingface.co/datasets
    MATH=deepmind/math_dataset/resolve/1735887a7bc6267d42ad58da8454ced5227db17c
    APE=MU-NLPC/Calc-ape210k/resolve/5142d8cea9154be7f1825c3956b176bea8270d68/original-splits/train-00000-of-00001-94f3143b81911768.parquet
    DAILY=peoples-daily-ner/peoples_daily_ner/resolve/984c57a053b86b5ff268b21950d1d2965bff1c5a/peoples_daily_ner/train/0000.parquet
    SENT=seamew/ChnSentiCorp/resolve/6916ece3dde06731f8be0a3a6b12fa28b731ff0d/default/chn_senti_corp-train.parquet
    CLUE=https://storage.googleapis.com/cluebenchmark/tasks
    ULNER=3fa34488818e91fc502bdd764d480feb6b39314f
    FILES=(
        "${FILES[@]:1}"
        "$RAW/rl_add_sub.parquet|65996122|5fce6cb3063a8068fb0b41b5fe96f10ee470d3763f8d2550c95ddeaba9dc67ca|$HF/$MATH/arithmetic__add_or_sub/train/0000.parquet?download=true|$ORIGIN/$MATH/arithmetic__add_or_sub/train/0000.parquet"
        "$RAW/rl_mul.parquet|51510733|282baed014eb73ea864ed630eb2213977aafe9945cd377d09ea653fe1baa566d|$HF/$MATH/arithmetic__mul/train/0000.parquet?download=true|$ORIGIN/$MATH/arithmetic__mul/train/0000.parquet"
        "$RAW/rl_div.parquet|48379513|d412830b52a47a859f7ec69fb93fd2b5b6f24d19b5297d1c68866314da8f370a|$HF/$MATH/arithmetic__div/train/0000.parquet?download=true|$ORIGIN/$MATH/arithmetic__div/train/0000.parquet"
        "$RAW/rl_compare.parquet|46634970|a06d801f966b0e858bf647dad3686cac6c4a036442b003af87d0c32acc3b277f|$HF/$MATH/comparison__pair/train/0000.parquet?download=true|$ORIGIN/$MATH/comparison__pair/train/0000.parquet"
        "$RAW/rl_ape_train.parquet|49628748|09f4fb7a2f86b1eb28750f7c61dbdac739aa21b07550278dae3fa087a687ca5b|$HF/$APE?download=true|$ORIGIN/$APE"
        "$RAW/rl_daily_ner.parquet|2040531|49265d12b04571662c5cd003019f39bf1c066717af86eee59619362cf9a5a9e6|$HF/$DAILY?download=true|$ORIGIN/$DAILY"
        "$RAW/rl_sentiment.parquet|2217608|8865d41aef0f1a86acea47522705e1b32df571af064120cc15c6f396b048f2b7|$HF/$SENT?download=true|$ORIGIN/$SENT"
        "$RAW/rl_c3.zip|3495930|20dfa683c57c9795129e22d8dd0c299d6b2a29fbc84758ef2ebdb8b2904d7e12|$CLUE/c3_public.zip"
        "$RAW/rl_ocnli.zip|2195457|672220f457c07cda3e673c20dfc2079803451c3cf3893e7b90ceea3203236e74|$CLUE/ocnli_public.zip"
        "$RAW/rl_ulner.jsonl|1375268|f177a9c825795b5ce28b03da201d268db85f12ee0f1d072a1fd43971d7fc91c0|https://cdn.jsdelivr.net/gh/Xu-913/ULNER@$ULNER/train.json|https://raw.githubusercontent.com/Xu-913/ULNER/$ULNER/train.json"
        "$RAW/rl_wsc.zip|281384|ebe5f357b19392d601be401b2fd4246983f534809a078eab7bda1de418fb3ffe|$CLUE/cluewsc2020_public.zip"
        "$RAW/ape210k_valid.jsonl|1955771|4dd04177b44ba930d4a318934fe8c0de9fb2c510825a27dd2129280c1a2a5df1|https://cdn.jsdelivr.net/gh/Chenny0808/ape210k@$APE210K/data/valid.ape.json|https://raw.githubusercontent.com/Chenny0808/ape210k/$APE210K/data/valid.ape.json"
    )
elif [[ $profile == sft-posttrain ]]; then
    MINIMIND_MS=https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/74aad49fa4443e7ed640d44bc4e9c7d1fe71ada5
    MINIMIND_HF=https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5
    FILES=(
        "$RAW/minimind_agent_rl_math.jsonl|18372683|5f2f6f8e90d8d5c698561b7540ec8b4bc8cb0a568e329cd4e7fc4d378ccd60cb|$MINIMIND_MS/agent_rl_math.jsonl|$MINIMIND_HF/agent_rl_math.jsonl"
        "$RAW/tinybrain_rl_small.parquet|30093055|7c38d48705a3f2a2d82a0b9b0364c5ac6a501faf5a98992d4b24bbc192745b94|$TINYBRAIN/posttrain/rl_small.parquet"
    )
elif [[ $profile == sft-public ]]; then
    CQIA=m-a-p/COIG-CQIA/resolve/8b55868c6168adf86c30e7ca0f782cca1c514297
    GITHUB=https://raw.githubusercontent.com
    CDN=https://cdn.jsdelivr.net/gh
    BAIDU=https://dataset-bj.cdn.bcebos.com/qianyan
    RISA=terryqj0107/RiSAWOZ
    REV=1e2d3be2b25a0540519db1664a172d85ddd62b29
    RISA_FILE=RiSAWOZ-data/task5-data-Unified-generative-ellipsis-and-coreference-resolution.zip
    REWRITE=liu-nlper/dialogue-utterance-rewriter
    REWRITE_REV=3e0289d12e9bbfe1fb350f2b7377efd732dc2896
    FILES=(
        "$RAW/dureader_robust-data.tar.gz|20518631|99bed9ced8995df1c89b9789f890c27a13b4650a56b4d973907cc28da8bd9f0f|$BAIDU/dureader_robust-data.tar.gz"
        "$RAW/duee_1_0.zip|5613463|15c45b64cdbc2da61386993db2567fb4004ad76a490a00d0e880b9d16ad599dd|$BAIDU/DuEE_1_0.zip"
        "$RAW/risawoz_rewrite.zip|6507944|9ea1107e1503e9f6adcf62d593880b53405f269e5212a2d4585210738cd79991|$CDN/$RISA@$REV/$RISA_FILE|$GITHUB/$RISA/$REV/$RISA_FILE"
        "$RAW/dialogue_rewrite_train.txt|1879801|8488a3381349f5c9fef5bc860d078621daee60bc1be61d8190ab3ac5f4c71634|$CDN/$REWRITE@$REWRITE_REV/data/train.txt|$GITHUB/$REWRITE/$REWRITE_REV/data/train.txt"
        "$RAW/cqia_10why.jsonl|242877|e72938fdeba6409103e7dc3dae49af38db7828a13873f0cff54d941d231003ac|https://hf-mirror.com/datasets/$CQIA/wiki/10why_final.jsonl|https://huggingface.co/datasets/$CQIA/wiki/10why_final.jsonl"
        "$RAW/cqia_wikihow.jsonl|11519024|ec172b8616c589bc28b5be5c77ae4b0659e401184848127517bc8352497d57ca|https://hf-mirror.com/datasets/$CQIA/wikihow/wikihow.jsonl|https://huggingface.co/datasets/$CQIA/wikihow/wikihow.jsonl"
        "$RAW/cqia_zhihu.jsonl|7364243|3263b3c24c94bdb6ad3b9b547594aa1b5c4d3786fa456780c893af28ca86ab20|https://hf-mirror.com/datasets/$CQIA/zhihu/zhihu_score9.0-10_clean_v10.jsonl|https://huggingface.co/datasets/$CQIA/zhihu/zhihu_score9.0-10_clean_v10.jsonl"
        "$RAW/cqia_classical_translation.jsonl|649287|3c4bac0833cb3cc782e253b755a35662d7011a1a58a2376d0276b492d2e2c7d6|https://hf-mirror.com/datasets/$CQIA/chinese_traditional/translate_classical_chinese.jsonl|https://huggingface.co/datasets/$CQIA/chinese_traditional/translate_classical_chinese.jsonl"
    )
elif [[ $profile == sft-comparison ]]; then
    RETAIL=ygan/Chinese-Ambiguous-Reference
    RETAIL_REV=3fe3a42233571914ee4a5ccaec3f3af97966d9c9
    FILES=(
        "$RAW/chinese_ambiguous_reference.json|2185303|36631734421c1b892b30e9f7298ab1f29bfc1de5ccc59fe14bbc91a1256377fe|https://cdn.jsdelivr.net/gh/$RETAIL@$RETAIL_REV/All%20Conversation.json|https://raw.githubusercontent.com/$RETAIL/$RETAIL_REV/All%20Conversation.json"
    )
elif [[ $profile == pretrain ]]; then
    LOGIQA=ff6c4cbca47627b3ac2da94a29fa28204a167b41
    CMID=Mxode/CMID-Chinese_Math_Instruct_Dataset/resolve/ca453468bf048d445ffbfe11f0f0d8b67105244b/train.jsonl
    BOOKS=https://www.modelscope.cn/datasets/opencsg/Chinese-Cosmopedia/resolve/cf633325fffaa42d0e12b911d73694dfaabc4a39/data
    FILES=("$RAW/pretrain_mini.parquet|10303014056|146dfc88175351516e82c5d3205a3f0928ce6cc9758bb12a30ddff45897e7949|$TINYBRAIN/pretrain_mini.parquet" "${FILES[@]}"
        "$RAW/ape210k_valid.jsonl|1955771|4dd04177b44ba930d4a318934fe8c0de9fb2c510825a27dd2129280c1a2a5df1|https://cdn.jsdelivr.net/gh/Chenny0808/ape210k@$APE210K/data/valid.ape.json|https://raw.githubusercontent.com/Chenny0808/ape210k/$APE210K/data/valid.ape.json"
        "$RAW/logiqa_train.txt|4727198|29bcf6a15ac72729548cb4345afa2a0c70816aea13d77a5827385c18fd041466|https://cdn.jsdelivr.net/gh/lgw863/LogiQA-dataset@$LOGIQA/zh_train.txt|https://raw.githubusercontent.com/lgw863/LogiQA-dataset/$LOGIQA/zh_train.txt"
        "$RAW/logiqa_eval.txt|438544|8d5375b94568222e0e37e8305ae5603f23721c1937c4bdeeb041e275f218c4cf|https://cdn.jsdelivr.net/gh/lgw863/LogiQA-dataset@$LOGIQA/zh_eval.txt|https://raw.githubusercontent.com/lgw863/LogiQA-dataset/$LOGIQA/zh_eval.txt"
        "$RAW/logiqa_test.txt|451802|74883e3f634cc5d5fd24a7218e6094e80d376f296419ba8be7287a1142311d9d|https://cdn.jsdelivr.net/gh/lgw863/LogiQA-dataset@$LOGIQA/zh_test.txt|https://raw.githubusercontent.com/lgw863/LogiQA-dataset/$LOGIQA/zh_test.txt"
        "$RAW/cmid_zh.jsonl|586788394|f99b6103a1b278eaa630706e314cbe7f19b9c8adde663320ebb85bbc664e3d53|https://hf-mirror.com/datasets/$CMID|https://huggingface.co/datasets/$CMID"
        "$RAW/cosmopedia_zh_00000.parquet|1214734067|4dbf27993cd79d66893701fefd7e1327dbb6b063b3b9e3e258d5b552c24e0d9d|$BOOKS/00000.parquet"
        "$RAW/cosmopedia_zh_00001.parquet|1214510001|8a8c962a6f54fd1544274ee5b9d85c4d8da33674de0ff2eeecabc6af73be2bc5|$BOOKS/00001.parquet"
        "$RAW/cosmopedia_zh_00002.parquet|1211407570|0f396ce7eac19bd2a17d514cf841f19226e6e31c2d3ef42bf1ee122ecfea847b|$BOOKS/00002.parquet"
    )
else
    MS=https://www.modelscope.cn/datasets
    HF=https://huggingface.co/datasets
    GH=https://raw.githubusercontent.com
    CDN=https://cdn.jsdelivr.net/gh
    XDAILY=6e7ecf54c9f169215b4b8c18995c7aac74117127
    CROSSWOZ=df82c9fdff91b9b130f2d6b89110d3870ba6260e
    MATH23K=b1135a5dddc77bcc30b4e8b021b25c68d6e15dea
    RISAWOZ=1e2d3be2b25a0540519db1664a172d85ddd62b29
    CMRC=c0eb1b6ba219847457e6af3180da722bbeb656af
    FILES+=(
        "$RAW/sft_t2t.jsonl|14096018369|b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79|$MS/gongjy/minimind_dataset/resolve/74aad49fa4443e7ed640d44bc4e9c7d1fe71ada5/sft_t2t.jsonl|$HF/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/sft_t2t.jsonl"
        "$RAW/belle_train_2m_cn.jsonl|1938178724|71f0807082eb991d3ebab0cb67fe06df59841ba7501a452fe4bca051f0967a8b|$MS/AI-ModelScope/train_2M_CN/resolve/8385f175ef3bb809f545ef8de9c1a6ba5f65f983/train_2M_CN.jsonl"
        "$RAW/firefly-train-1.1M.jsonl|1171119212|31866264531f849b3eddd5a8bc51e6e611226425654188ac05c94fd283a658c7|$MS/AI-ModelScope/firefly-train-1.1M/resolve/66e311d6f09ec795b3389ebb439e6536bf73acc6/firefly-train-1.1M.jsonl|$HF/YeungNLP/firefly-train-1.1M/resolve/92947564f0b6bac44c405272df8cd7247937fc2d/firefly-train-1.1M.jsonl"
        "$RAW/xdailydialog_zh_train.txt|5213086|cb34993c5c3eb7a8c6d3e620fba7f54a1677e4151860497e726ac5d4a96b7bf2|$CDN/liuzeming01/XDailyDialog@$XDAILY/data/zh_train_human.txt|$GH/liuzeming01/XDailyDialog/$XDAILY/data/zh_train_human.txt"
        "$RAW/crosswoz_train.zip|13624132|b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8|$CDN/thu-coai/CrossWOZ@$CROSSWOZ/data/crosswoz/train.json.zip|$GH/thu-coai/CrossWOZ/$CROSSWOZ/data/crosswoz/train.json.zip"
        "$RAW/math23k_train.json|8357959|1d39158aa46dbe6a84b06c5e81dc42bf67435ec7acd93f579202fc318b189322|$CDN/SCNU203/Math23k@$MATH23K/math23k_train.json|$GH/SCNU203/Math23k/$MATH23K/math23k_train.json"
        "$RAW/cluener_public.zip|1054686|6dcc30e233034ecd91675182db690be187e61c5a3b5e96bf9f6b971ba8f132fa|https://storage.googleapis.com/cluebenchmark/tasks/cluener_public.zip?generation=1578639767592697"
        "$RAW/risawoz_dst.zip|7416644|c149447ec9f9bd12d4f0d7e979161f5a1140c51ae68223451c25c7cad1a0d2cb|$GH/terryqj0107/RiSAWOZ/$RISAWOZ/RiSAWOZ-data/task2-data-DST.zip|$CDN/terryqj0107/RiSAWOZ@$RISAWOZ/RiSAWOZ-data/task2-data-DST.zip"
        "$RAW/cmrc2018_train.json|7408757|5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212|$CDN/ymcui/cmrc2018@$CMRC/squad-style-data/cmrc2018_train.json|$GH/ymcui/cmrc2018/$CMRC/squad-style-data/cmrc2018_train.json"
        "$RAW/xinhua_idioms.json|10319857|1d4b4f454ce1c416d6a1ab2369d6e66c0ff99e04390172eef70790499e21ce19|https://cdn.jsdelivr.net/gh/pwxcoo/chinese-xinhua@fe6d6c2e8baa82187f4c96bbe042e43f96c05666/data/idiom.json|https://raw.githubusercontent.com/pwxcoo/chinese-xinhua/fe6d6c2e8baa82187f4c96bbe042e43f96c05666/data/idiom.json"
        "$RAW/nlpcc_kbqa.train|4763796|fcda0b875db582abb421e082a9fe5b38928ec9835c89935f770d74fd1dec020f|https://cdn.jsdelivr.net/gh/nanduan/NLPCC-KBQA@67977ca33fa628af67b41ae550aba6de002bedc5/nlpcc2016-2018.kbqa.train|https://raw.githubusercontent.com/nanduan/NLPCC-KBQA/67977ca33fa628af67b41ae550aba6de002bedc5/nlpcc2016-2018.kbqa.train"
        "$RAW/fcgec_train_filtered.json|14196835|d0a4ce3826935be6d84f6421c1cabb9a93a0792d77c9da48b2543fc6872600dd|https://cdn.jsdelivr.net/gh/xlxwalex/FCGEC@851cfb043e9cca8bc2f866d46987e10b24b1b9d6/data/FCGEC_train_filtered.json|https://raw.githubusercontent.com/xlxwalex/FCGEC/851cfb043e9cca8bc2f866d46987e10b24b1b9d6/data/FCGEC_train_filtered.json"
        "$RAW/bq_corpus.zip|3026847|e882e6c7d942cdb3060db2cc67a9c51ee94a8ac1b01c2ac070e899ed542a5b74|https://bj.bcebos.com/paddlenlp/datasets/bq_corpus.zip"
        "$RAW/lcqmc.zip|6990130|ee5f689bebac13da576e033ed9373a33715f927f9916c2612f74231643e225aa|https://bj.bcebos.com/paddlenlp/datasets/lcqmc.zip"
        "$RAW/cn_statistical_streets.csv|1630789|831dc1c483079cee166717118e57f4b69ef6212c699dbd4bff868b59513ac14b|https://cdn.jsdelivr.net/gh/modood/Administrative-divisions-of-China@c49d495b40ac73eb1a66f6eeae5f8fd10696f035/dist/streets.csv|https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/c49d495b40ac73eb1a66f6eeae5f8fd10696f035/dist/streets.csv"
        "$RAW/cn_rail_lines.json|659025|712e7adef302f93f6e7f0a05414f10bd82adc4c5eb2be378c8f17325d81005a2|https://github.com/wensimehrp/chinese-railway-gtfs/releases/download/gtfs-20261124-112841/lines.json"
        "$RAW/drcd_train.json|15094666|5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a|$GH/DRCKnowledgeTeam/DRCD/b944790de5af02c5fbb7cd9cb1473d27d169eebf/DRCD_training.json|$CDN/DRCKnowledgeTeam/DRCD@b944790de5af02c5fbb7cd9cb1473d27d169eebf/DRCD_training.json"
        "$RAW/msra_ner_bio_train.txt|13904440|62befe1988b0981834f6f9007ffd5de03c33eceab5dd5cd52fa43546b9221c5f|$GH/yaleimeng/NER_corpus_chinese/ddc7c5ada60a348907792495fd997d121d48949c/MSRA/BIO_train.txt|$CDN/yaleimeng/NER_corpus_chinese@ddc7c5ada60a348907792495fd997d121d48949c/MSRA/BIO_train.txt"
        "$RAW/tableqa_train_questions.jsonl|10195323|5a8d54381174b28d386ff1ae46e6909ecc04cadd1327b33706d9088580a879fd|$GH/ZhuiyiTechnology/TableQA/46aff3e65ff5db1f90a4094a3c4c411f673b3a5c/train/train.json|$CDN/ZhuiyiTechnology/TableQA@46aff3e65ff5db1f90a4094a3c4c411f673b3a5c/train/train.json"
        "$RAW/tableqa_train_tables.jsonl|37737782|251b8240f8cf1ef5341a44023fabd33c289b4e33ce09690650508f730924de67|$GH/ZhuiyiTechnology/TableQA/46aff3e65ff5db1f90a4094a3c4c411f673b3a5c/train/train.tables.json|https://github.com/ZhuiyiTechnology/TableQA/raw/46aff3e65ff5db1f90a4094a3c4c411f673b3a5c/train/train.tables.json"
    )
fi

TOTAL_BYTES=0
for entry in "${FILES[@]}"; do
    IFS='|' read -r relative_path expected_bytes _ <<< "$entry"
    TOTAL_BYTES=$((TOTAL_BYTES + expected_bytes))
    printf '  %s  (%s 字节)\n' "$relative_path" "$expected_bytes"
done
awk -v bytes="$TOTAL_BYTES" 'BEGIN { printf "清单大小：%.3f GB（已有完整文件将校验后复用）\n", bytes / 1000000000 }'

command -v curl >/dev/null 2>&1 || fail '未找到 curl，请先安装。'
if command -v sha256sum >/dev/null 2>&1; then
    HASH_COMMAND=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    HASH_COMMAND=(shasum -a 256)
else
    fail '未找到 sha256sum 或 shasum，请先安装其中一个。'
fi

cleanup_lock() {
    if [[ -n "$LOCK_FILE" ]]; then
        rm -f -- "$LOCK_FILE"
        LOCK_FILE=
    fi
}
trap cleanup_lock EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

file_bytes() {
    wc -c < "$1" | tr -d '[:space:]'
}

verify_file() {
    local path="$1" expected_size="$2" expected_hash="$3" actual_size actual_hash
    actual_size="$(file_bytes "$path")"
    if [[ "$actual_size" != "$expected_size" ]]; then
        printf '大小不符：%s（应为 %s，实际 %s 字节）\n' "$path" "$expected_size" "$actual_size" >&2
        return 1
    fi
    # 从标准输入计算摘要，避免路径中的空格、反斜杠影响摘要输出解析。
    actual_hash="$("${HASH_COMMAND[@]}" < "$path")"
    actual_hash="${actual_hash%% *}"
    if [[ "$actual_hash" != "$expected_hash" ]]; then
        printf 'SHA-256 不符：%s\n预期：%s\n实际：%s\n' "$path" "$expected_hash" "$actual_hash" >&2
        return 1
    fi
}

download_file() {
    local relative_path="$1" expected_size="$2" expected_hash="$3"
    local url="$4" mirror="$5" endpoint
    local curl_flags=(--fail --location --show-error --progress-bar
        --proto '=https' --proto-redir '=https' --connect-timeout 20
        --speed-limit 1 --speed-time 120 --retry 3 --retry-delay 2)
    local target="$PROJECT_ROOT/$relative_path" partial lock_path partial_size status
    partial="$target.part"
    lock_path="$target.lock"
    mkdir -p -- "$(dirname -- "$target")"
    if ! (set -C; printf '%s\n' "$$" > "$lock_path") 2>/dev/null; then
        fail "无法取得文件锁：${lock_path}。检查是否有另一下载进程；若进程已结束，再清理残留锁。"
    fi
    LOCK_FILE="$lock_path"

    [[ ! -L "$target" && ! -L "$partial" ]] || fail "下载目标不能是符号链接：$target 或 $partial"
    if [[ -e "$target" ]]; then
        [[ -f "$target" ]] || fail "目标已存在且不是普通文件：$target"
        printf '检查已有文件：%s\n' "$target"
        if verify_file "$target" "$expected_size" "$expected_hash"; then
            printf '校验通过，跳过下载。\n'
            cleanup_lock
            return 0
        fi
        fail "已有文件不完整或已改变，未覆盖。请将其移走或重命名后重试：$target"
    fi

    partial_size=0
    if [[ -e "$partial" ]]; then
        [[ -f "$partial" ]] || fail "临时路径不是普通文件：$partial"
        partial_size="$(file_bytes "$partial")"
        [[ "$partial_size" -le "$expected_size" ]] || fail "临时文件超出预期大小；请移走或重命名后重试：$partial"
    fi
    # 已传完但尚未改名的临时文件直接校验，不再次请求 Range，避免 HTTP 416。
    if [[ "$partial_size" -lt "$expected_size" ]]; then
        printf '下载：%s（从 %s 字节开始）\n' "$relative_path" "$partial_size"
        for endpoint in "$url" "$mirror"; do
            [[ -n "$endpoint" ]] || continue
            if curl "${curl_flags[@]}" --continue-at - --output "$partial" "$endpoint"; then
                status=0
                break
            else
                status=$?
            fi
            # 部分 CDN 不支持 Range；清除续传选项后由 curl 从头写入临时文件。
            if [[ $status == 33 ]]; then
                printf '该地址不支持续传，重新获取此文件。\n'
                if curl "${curl_flags[@]}" --output "$partial" "$endpoint"; then
                    status=0
                    break
                else
                    status=$?
                fi
            fi
        done
        if [[ $status -ne 0 ]]; then
            printf '下载失败（curl %s）。临时文件已保留，重跑同一命令续传：%s\n' "$status" "$partial" >&2
            return "$status"
        fi
    fi
    printf '校验大小与 SHA-256：%s\n' "$relative_path"
    if ! verify_file "$partial" "$expected_size" "$expected_hash"; then
        fail "临时文件未通过校验，未标记为完成。请移走或重命名后重新下载：$partial"
    fi
    mv -- "$partial" "$target"
    printf '完成：%s\n' "$target"
    cleanup_lock
}

for entry in "${FILES[@]}"; do
    IFS='|' read -r relative_path expected_bytes expected_sha url mirror <<< "$entry"
    download_file "$relative_path" "$expected_bytes" "$expected_sha" "$url" "$mirror"
done
printf '全部 %s 个文件已通过大小与 SHA-256 校验。\n' "${#FILES[@]}"

if [[ $profile == pretrain ]]; then
    (cd -- "$PROJECT_ROOT" && python -B -m src.pretraining.supplement)
fi

if [[ $profile == sft ]]; then
    for part in --sft-public --sft-comparison --sft-posttrain; do
        bash "$SCRIPT_DIR/download_data.sh" "$part"
    done
    (cd -- "$PROJECT_ROOT" && python -m src.alignment.sources.notices --download)
fi

if [[ $profile == sft-comparison ]]; then
    fetch_snapshot() {
        local target="$PROJECT_ROOT/$RAW/$1" url="$2" staged
        if [[ -s "$target" ]]; then
            printf '复用快照：%s\n' "$target"
            return
        fi
        staged=$(mktemp "$target.XXXXXX")
        if curl --fail --location --show-error --silent --retry 2 --max-time 45 \
                --proto '=https' --proto-redir '=https' --output "$staged" "$url" && [[ -s "$staged" ]]; then
            # 只发布首次成功下载的快照，避免并发重跑更新评测记录。
            if ! ln -- "$staged" "$target" && [[ ! -s "$target" ]]; then
                rm -f -- "$staged"
                fail "无法保存快照：$target"
            fi
            rm -f -- "$staged"
            printf '已保存快照：%s\n' "$target"
        else
            rm -f -- "$staged"
            fail "下载快照失败：$url"
        fi
    }
    fetch_snapshot hk_edb_school_locations.csv \
        'https://www.edb.gov.hk/attachment/en/student-parents/sch-info/sch-search/sch-location-info/SCH_LOC_EDB.csv'
    fetch_snapshot hk_td_park_snapshot.json \
        'https://portal.csdi.gov.hk/server/rest/services/common/td_rcd_1638948197838_85279/FeatureServer/0/query?f=json&outFields=OBJECTID,park_id,name_sc,displayAddress_sc,district_sc,opening_status,height&resultRecordCount=2000&returnGeometry=false&where=1%3D1'
    fetch_snapshot hkpl_computer_snapshot.json \
        'https://sls.hkpl.gov.hk/api/cfm-admin-service/open-api/library/selectLibraryPageInfoForPSI?language=zh-CN&reqPage=1&sizePerPage=9999'
fi
