for d in attachment/*/; do
    rsync -a "$d" dev/dev_databases/
done

for d in scope/*/; do
    rsync -a "$d" dev/dev_databases/
done

for d in vague/*/; do
    rsync -a "$d" dev/dev_databases/
done