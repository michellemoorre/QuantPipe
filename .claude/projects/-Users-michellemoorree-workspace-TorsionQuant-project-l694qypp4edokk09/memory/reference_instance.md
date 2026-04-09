---
name: reference_instance
description: TheStage H100 instance SSH connection details for code deployment
type: reference
---

Instance: `instancerented-fzz5o6tkglj4mjtb` (mikhail-h100)
IP: `89.169.109.142`
SSH key: `~/.ssh/SSH_Key_for_TheStage`
User: `ubuntu`
Code path: `/home/ubuntu/TorsionQuant/`
Deploy command: `rsync -avz --delete --exclude '.git' --exclude 'runs/' --exclude '.agents/' --exclude '__pycache__' --exclude '.venv' --exclude '*.pyc' --exclude '.claude/' -e "ssh -i ~/.ssh/SSH_Key_for_TheStage" /Users/michellemoorree/workspace/TorsionQuant/project-l694qypp4edokk09/ ubuntu@89.169.109.142:/home/ubuntu/TorsionQuant/`
