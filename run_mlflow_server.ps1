$env:MLFLOW_S3_ENDPOINT_URL=$env:S3_ENDPOINT_URL
$env:AWS_ACCESS_KEY_ID=$env:AWS_ACCESS_KEY_ID
$env:AWS_SECRET_ACCESS_KEY=$env:AWS_SECRET_ACCESS_KEY
$env:AWS_BUCKET_NAME=$env:S3_BUCKET_NAME
$DB_URI = "postgresql://$env:DB_USER`:$env:DB_PASSWORD@$env:DB_HOST`:$env:DB_PORT/$env:DB_NAME"

mlflow server `
    --backend-store-uri $DB_URI `
    --registry-store-uri $DB_URI `
    --default-artifact-root s3://$env:AWS_BUCKET_NAME `
    --no-serve-artifacts