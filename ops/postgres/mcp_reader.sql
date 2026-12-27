-- The database role the MCP read server connects as: SELECT on the five tables its tools read, nothing else.
-- Run it as the database owner after the app has migrated the schema, and again after a migration adds a table:
--   read -rs EXCHANGE_REPLAY_MCP_READER_PASSWORD && export EXCHANGE_REPLAY_MCP_READER_PASSWORD
--   psql -d exchange -f ops/postgres/mcp_reader.sql
-- Supply the password from a protected source (the prompt above or a secrets manager), never typed into the command:
-- psql reads it from the environment, so it stays out of the process list and of shell history.
\set ON_ERROR_STOP on
\getenv reader_password EXCHANGE_REPLAY_MCP_READER_PASSWORD
SELECT 'CREATE ROLE exchange_mcp_reader LOGIN' WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'exchange_mcp_reader')
\gexec
ALTER ROLE exchange_mcp_reader PASSWORD :'reader_password';
-- Server-side default, so a session that forgets to ask for a read-only transaction still gets one.
ALTER ROLE exchange_mcp_reader SET default_transaction_read_only = on;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM exchange_mcp_reader;
GRANT USAGE ON SCHEMA public TO exchange_mcp_reader;
GRANT SELECT ON customers, orders, order_items, catalog_variants, cases TO exchange_mcp_reader;

-- An existing login of this name may have been given write rights or membership in other roles; refuse to serve it then.
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member WHERE r.rolname = 'exchange_mcp_reader')
     OR EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'exchange_mcp_reader' AND (rolsuper OR rolbypassrls OR rolcreaterole OR rolcreatedb)) THEN
    RAISE EXCEPTION 'exchange_mcp_reader belongs to other roles or holds extra attributes; drop it and provision again';
  END IF;
END $$;
