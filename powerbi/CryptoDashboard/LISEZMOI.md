# Crypto Dashboard (DirectQuery)

1. Dans le dossier du projet : `docker compose up --build -d`
2. Créer les vues (PowerShell, depuis le dossier du projet, adapter le chemin) :

       docker compose cp "C:\chemin\CryptoDashboard\config\create_views.sql" postgres:/tmp/views.sql
       docker compose exec postgres psql -U crypto_user -d crypto_market -f /tmp/views.sql

3. Ouvrir `CryptoDashboard.pbip`, onglet Database : crypto_user et le mot de passe du .env.
4. Cliquer sur Refresh, puis File > Save as > .pbix.
