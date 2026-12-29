# Navi Council 5.2.0-rc1 非同期受付

開発版。既存の同期コマンドと同じ OAuth 利用者、スコープ、Gatekeeper、モデル選定を使う。新しい HTTP 入口は設けない。NAVI_JOB_DB 未指定では非同期受付を無効にする。既存の同期 SEELE や MAGI のログは移行されない。

## 受付前の条件

単一インスタンス、Python 3.11 以降、永続ボリューム上の専用ディレクトリ（所有者のみ、0700）と SQLite ファイル（0600）が必要。別インスタンスや一時ファイルでは再起動をまたぐ保証がない。DB は平文で回答を含む。公開・非機密案件に限定し、DB を Git や公開領域に置かない。

外部で承認済みの一意な予約IDを受付IDとして兼用する。16〜64文字の英数字とハイフン、アンダースコアのみ。受付応答が消えても同じIDで照会できる。外部の予算管理者が共有枠確保、無料資格、勤務時間、モデル資格、STOP、個別承認を確認した後にだけ、信頼されたホスト側から次を呼ぶ。ネットワーク経由で予約を作成する機能はない。

~~~python
from council_jobs import Jobs
store = Jobs(private_absolute_db_path, allowed_user_id)
store.provision(reservation_id, exact_public_command, deadline_unix_seconds, reserved_posts)
~~~

期限は現在から最長1時間の整数秒。勤務終了までに精算できる期限を外部で設定する。予約は単一レビュー1回、公開SEELEは最大14回分を必要とする。ABCD初回合計12回枠で14回分を予約しない。単一の対象は [STABLE] [GROQ_HIGH] [NVIDIA] [NVIDIA_VL] のいずれか、公開SEELEは [SEELE_PUBLIC][SEELE]。複合コマンド、MAGI、COMMITTEE は非同期対象外。認可済みのコマンド全文を照合する。DBに入力本文を予約時保存しない。

## 呼出手順

1. [JOB_SUBMIT] id exact-public-command を consult_gemini に渡す。accepted は受付のみ。同一IDと同一内容の再受信は現在の状態だけを返す。内容変更は conflict。未予約の送信は禁止。
2. 応答が途切れたら [JOB_STATUS] id を使う。running、unknown、stopped、expired、not_found は処理完了を証明しない。自動再実行・自動返金・別IDでの再送は禁止。
3. result_available なら [JOB_RESULT] id 0 から next_offset が null になるまで順に chunk を連結。UTF-8のSHA256を digest と照合してから JSON を解釈する。業務結果と実通信数は復元した本文の status、error、api_attempts、api_events、各席の記録で判定する。外側の照会自体はモデルを呼ばない。reserved_posts は送信前に確保した枠で、実通信数とは異なる。
4. [JOB_STOP] id は次の通信を止め、遅着結果を採用しない。実行中の送信は取り消せない。DB名に .stop を付けたファイルがある間は受付と新規送信を止める。個別停止は解除不可。既存同期処理は対象外。

## 運用上の限界

結果は保存から1時間後以降の次の照会で失効・削除する。再実行防止のためIDと処理状態などは残す。実行中にホストが落ちた場合は再開せず、期限後に unknown とする。完了前のラウンド内容は永続化しない。期限超過、保存失敗、4 MB超過時も結果を保証しない。共有予算の実測・予約・精算、無料枠、ホストをまたぐ排他、独立停止、どっとの認証は外部依存。B23/B24は隔離試験用でこの変更から呼び出さない。

## 再現試験

Python 3.12 で依存を導入した隔離環境から python -m unittest -v test_council_jobs を実行。HTTPとモデルはテスト用の代替を使用。実配備前に永続領域、実行主体、共有予約の発行元、停止・失効手順を別途確認する。設定を戻すときは処理中の案件を確認してから受付を停止し、未精算DBを保全する。
