-- Feature Store Database Initialization
-- Run on PostgreSQL startup

-- Create MLflow database
CREATE DATABASE mlflow;

-- Create Prefect database
CREATE DATABASE prefect;

-- Grant privileges
GRANT ALL PRIVILEGES ON DATABASE feature_store TO postgres;
GRANT ALL PRIVILEGES ON DATABASE mlflow TO postgres;
GRANT ALL PRIVILEGES ON DATABASE prefect TO postgres;

-- Feature store tables will be created by the application
-- This file ensures databases exist