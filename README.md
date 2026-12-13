# 港島EICU 業務マニュアル
![001](images/001.jpg)
## 目次
1. [業務マニュアル](manual/EICU_manual_for_doc.md) 
1. [当直医マニュアル](manual/EICU_manual_for_night_shift.md)
1. [救急科入院対応マニュアル](manual/1W_manual_for_doc.md)
1. [RRSマニュアル](RRS/RRS_manual_for_doc.md)
1. [教育コンテンツ](education/EICU_education.md)

## EICUノート（NotebookLM）
AIへの質疑応答はNotebookLMで行います（旧myGPTsは終了しました）。
- 登録リンク: <!-- TODO: NotebookLMの共有リンクが発行されたらここに貼り付けてください -->
- 登録用ソースファイル: [for_notebooklm/](for_notebooklm/)（自動生成・直接編集しないこと）

### 更新の手順
1. 各ディレクトリマニュアル（.md）を修正してpushする
2. GitHub Actionsが`for_notebooklm/`を自動再生成・コミットする（[.github/workflows/notebooklm-build.yml](.github/workflows/notebooklm-build.yml)）
3. NotebookLMで、変更のあったファイルを削除→再登録する（git diffで変更ファイルが分かります）

載せるファイルの一覧は[tools/notebooklm_sources.toml](tools/notebooklm_sources.toml)で管理しています。

なお、旧myGPTs用のまとめは[archive/for_myGPTs/](archive/for_myGPTs/)に保存してあります。