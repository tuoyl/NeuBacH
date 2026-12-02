# Installs the public key of the NeuBacH agent for this account, and says why a key login could still fail.
# Run by the user (needs the password), from the repository root in PowerShell:
#   cmd /c "ssh SERVER_ACCOUNT@SERVER_HOST sh -s < scripts\server\install_key.sh"
# Touches ~/.ssh/authorized_keys only: replaces the line of this key (a first attempt through a PowerShell pipe
# put a byte order mark in front of it), keeps every other line, and leaves the old file as authorized_keys.before_neubach.
KEY='no-port-forwarding,no-X11-forwarding,no-agent-forwarding ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIN+i/31hGTB7AQV70aUPVIdUX/1s9dQ9n+QotWviic8G neubach-agent'
F=$HOME/.ssh/authorized_keys
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
touch "$F" && cp -p "$F" "$F.before_neubach"
grep -v 'neubach-agent' "$F.before_neubach" > "$F.new"
printf '%s\n' "$KEY" >> "$F.new"
cat "$F.new" > "$F" && rm -f "$F.new" && chmod 600 "$F"
echo "KEY_INSTALLED lines of this key: $(grep -c 'neubach-agent' "$F"), other lines: $(grep -vc 'neubach-agent' "$F")"
echo "--- who, where, file system of the home"
id; hostname; df -hT "$HOME" 2>/dev/null | tail -1
echo "--- permissions sshd looks at"
d=$HOME/.ssh; for i in 1 2 3 4 5 6; do ls -ld "$d"; d=$(dirname "$d"); [ "$d" = / ] && break; done; ls -l "$F"
