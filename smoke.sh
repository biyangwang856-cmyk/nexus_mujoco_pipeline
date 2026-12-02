#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
case "${1:-}" in
    phone) exec bash run.sh --scene 0 '用 G2 右臂把桌上的手机放进开口手机盒，生成一条轨迹。' ;;
    return) exec bash run.sh --scene 0 '让 G2 用右臂拿起手机，再放回桌面原来的位置，生成一条轨迹。' ;;
    compose) exec bash run.sh --scene 1 '让 G2 右臂拿起手机，先把手机移到开口手机盒正上方，然后保持抓握并放回手机在桌面上的原位。采集一条成功轨迹。' ;;
    cross) exec bash run.sh --scene 0 --scene 1 '用 G2 右臂把手机放进开口手机盒，采集 2 条轨迹，使用不同桌面场景。' ;;
    cap) exec bash run.sh --scene 0 '用 G2 左右手把笔帽盖在笔上，放回桌上，生成一条完整成功轨迹。' ;;
    weigh) exec bash run.sh --scene 0 'G2 给空培养皿去皮，推开 XPR204E 右侧玻璃门，用右手拿起桌上样品瓶，从右侧开口进入并倒出惰性模拟颗粒到培养皿，撤出空瓶放回桌上，关门，双臂撤开，底盘后退，天平稳定显示 1.25 克。' ;;
    missing) exec bash run.sh --prepare-only '用 G2 在桌上打一只鞋带的蝴蝶结，生成一条轨迹。' ;;
    cleaner) exec bash run.sh --scene 0 '用 G2 右臂把清洗练习件放入超声清洗仪网篮，设置并确认 1 分钟，启动，等待结束，取出放到交接位。采一条轨迹。' ;;
    xs205) exec bash run.sh --scene 0 '用 G2 右臂打开 XS205 分析天平右侧玻璃门，把样品放在秤盘上并撤手，再关门并记录稳定读数。采一条轨迹。' ;;
    pipette) exec bash run.sh --scene 0 '用 G2 给 Crystalgen 移液枪装上枪头，从源容器吸取并转移 50 微升模拟水到目标容器。采一条轨迹。' ;;
    centrifuge) exec bash run.sh --scene 0 '用 G2 打开 HERMLE Z 32 HK，把离心管装入 1 号管位，关盖执行 DEMO-01 离心程序，停转后开盖取管并放回管架。采一条轨迹。' ;;
    crimp) exec bash run.sh --scene 0 '用 G2 按模拟练习工单依次放置壳体、石墨片、隔膜、锌片和垫圈。将组件送入 MSK-110 封口机，完成压合。采一条轨迹。' ;;
    *) echo 'Use: phone | return | compose | cross | cap | weigh | cleaner | xs205 | pipette | centrifuge | crimp | missing' >&2; exit 64 ;;
esac
