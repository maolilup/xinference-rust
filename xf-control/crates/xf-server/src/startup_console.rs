use std::io::{self, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

pub(crate) fn announce_auth(addr: SocketAddr, enabled: bool, setup_token: Option<&str>) {
    let result = write_auth(&mut io::stdout().lock(), addr, enabled, setup_token);
    if result.is_err() {
        let _ = write_auth(&mut io::stderr().lock(), addr, enabled, setup_token);
    }
}

fn write_auth(
    out: &mut impl Write,
    addr: SocketAddr,
    enabled: bool,
    setup_token: Option<&str>,
) -> io::Result<()> {
    if !enabled {
        writeln!(out, "Authentication disabled.")?;
    } else if let Some(token) = setup_token {
        let address = match addr.ip() {
            IpAddr::V4(ip) if ip.is_unspecified() => {
                SocketAddr::new(Ipv4Addr::LOCALHOST.into(), addr.port())
            }
            IpAddr::V6(ip) if ip.is_unspecified() => {
                SocketAddr::new(Ipv6Addr::LOCALHOST.into(), addr.port())
            }
            _ => addr,
        };
        writeln!(out, "Authentication enabled. Initial setup required. Use setup_token={token} at http://{address}/setup")?;
    } else {
        writeln!(out, "Authentication enabled. Admin setup already completed.")?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::write_auth;

    #[test]
    fn first_run_uses_the_bound_port_and_a_local_setup_link() {
        for (bind, url) in [
            ("0.0.0.0:19997", "http://127.0.0.1:19997/setup"),
            ("[::]:19997", "http://[::1]:19997/setup"),
        ] {
            let mut output = Vec::new();
            write_auth(&mut output, bind.parse().unwrap(), true, Some("test-token")).unwrap();
            let output = String::from_utf8(output).unwrap();
            assert!(output.contains("setup_token=test-token"));
            assert!(output.contains(url));
        }
    }

    #[test]
    fn subsequent_start_reports_authentication_state() {
        let addr = "127.0.0.1:19997".parse().unwrap();
        let mut output = Vec::new();
        write_auth(&mut output, addr, true, None).unwrap();
        write_auth(&mut output, addr, false, Some("test-token")).unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("Admin setup already completed"));
        assert!(output.contains("Authentication disabled"));
        assert!(!output.contains("test-token"));
    }
}
