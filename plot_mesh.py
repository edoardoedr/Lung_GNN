#!/usr/bin/env python
"""
Script per leggere e plottare file mesh in 3D.

Uso:
    python plot_mesh.py <path_to_mesh>
    python plot_mesh.py tests/mock_vtu/cylinder_0.vtu
    python plot_mesh.py tests/mock_xdmf/mock.xdmf
"""

import sys
import argparse
import numpy as np
import pyvista as pv
import meshio


def analyze_mesh_info(mesh):
    """Stampa informazioni sul mesh."""
    print("\n" + "="*60)
    print("📊 MESH ANALYSIS")
    print("="*60)
    
    print(f"\n📍 GEOMETRIA:")
    print(f"   Punti: {mesh.n_points}")
    print(f"   Celle: {mesh.n_cells}")
    
    bounds = mesh.bounds
    print(f"\n📐 BOUNDING BOX:")
    print(f"   X: [{bounds[0]:.4f}, {bounds[1]:.4f}]")
    print(f"   Y: [{bounds[2]:.4f}, {bounds[3]:.4f}]")
    print(f"   Z: [{bounds[4]:.4f}, {bounds[5]:.4f}]")
    
    if mesh.point_data.keys():
        print(f"\n📊 DATI PUNTI ({len(mesh.point_data)} disponibili):")
        for key, data in mesh.point_data.items():
            print(f"   {key}: {data.shape}")
            if len(data.shape) == 1:
                print(f"      Range: [{data.min():.6f}, {data.max():.6f}]")
            else:
                magnitude = np.linalg.norm(data, axis=1)
                print(f"      Min: {magnitude.min():.6f}, Max: {magnitude.max():.6f}")
    
    if mesh.cell_data.keys():
        print(f"\n📊 DATI CELLE ({len(mesh.cell_data)} disponibili):")
        for key, data in mesh.cell_data.items():
            if isinstance(data, dict):
                for cell_type, cell_array in data.items():
                    print(f"   {key} ({cell_type}): {cell_array.shape if hasattr(cell_array, 'shape') else len(cell_array)}")
            else:
                print(f"   {key}: {data.shape if hasattr(data, 'shape') else len(data)}")
    
    print("\n" + "="*60 + "\n")


def plot_mesh(mesh_path, show_edges=True, show_info=True, save_path=None, save_format="png", show_plot=True):
    """
    Legge e plotta un file mesh in 3D.
    
    Args:
        mesh_path: Path al file mesh
        show_edges: Se mostrare gli spigoli della mesh
        show_info: Se stampare informazioni sul mesh
        save_path: Path dove salvare il plot (es. 'output.png')
        save_format: Formato salvataggio ('png', 'jpg', 'html', 'obj')
        show_plot: Se mostrare il plot interattivo (False per server)
    """
    
    try:
        print(f"📖 Leggendo mesh: {mesh_path}")
        
        # Se è un file .mesh, leggi con meshio per miglior supporto
        if mesh_path.endswith('.mesh'):
            print("   (File .mesh rilevato, uso meshio per lettura ottimale)")
            mesh_meshio = meshio.read(mesh_path)
        
        mesh = pv.read(mesh_path)
        
        if show_info:
            analyze_mesh_info(mesh)
        
        # Rileva se mesh è 2D (Z costante)
        is_2d = np.allclose(mesh.points[:, 2], mesh.points[0, 2])
        if is_2d:
            print("⚠️  Mesh 2D rilevato (coordinate Z costanti)")
            print("   Aggiungo una piccola variazione per visualizzazione 3D migliore")
            # Aggiungi una piccola variazione a Z per renderlo visualizzabile
            mesh.points[:, 2] += np.random.normal(0, 0.01, mesh.n_points)
        
        # Crea plotter
        # Se non mostri il plot interattivo usa off_screen rendering (per server headless)
        plotter = pv.Plotter(window_size=(1400, 1000), off_screen=(not show_plot))
        
        # Determina quale feature usare per colorare
        feature_name = None
        feature_data = None
        
        # Priorità: velocity > pressure > Z coordinate
        if "velocity" in mesh.point_data:
            feature_name = "Velocità (magnitude)"
            feature_data = np.linalg.norm(mesh.point_data["velocity"], axis=1)
        elif "Velocity" in mesh.point_data:
            feature_name = "Velocity (magnitude)"
            feature_data = np.linalg.norm(mesh.point_data["Velocity"], axis=1)
        elif "pressure" in mesh.point_data:
            feature_name = "Pressione"
            feature_data = mesh.point_data["pressure"].flatten()
        elif "Pressure" in mesh.point_data:
            feature_name = "Pressure"
            feature_data = mesh.point_data["Pressure"].flatten()
        else:
            feature_name = "Coordinata Z"
            feature_data = mesh.points[:, 2]
        
        # Aggiungi mesh
        plotter.add_mesh(
            mesh,
            scalars=feature_data,
            cmap='viridis',
            show_edges=show_edges,
            edge_color='black',
            edge_opacity=0.3,
            opacity=0.9,
            point_size=5,
            render_points_as_spheres=True
        )
        
        # Aggiungi colorbar
        plotter.add_scalar_bar(title=feature_name, label_font_size=12)
        
        # Configurazione finale
        plotter.set_background('white')
        plotter.view_isometric()
        
        # Titolo con info mesh
        title = f"{mesh_path.split('/')[-1]}\n"
        title += f"Punti: {mesh.n_points} | Celle: {mesh.n_cells} | Feature: {feature_name}"
        plotter.add_title(title, font_size=14)
        
        print(f"🎨 Plottando mesh con colore basato su: {feature_name}")
        print(f"   💡 Usa il mouse per ruotare, scroll per zoom")
        print(f"   💡 Premi 'v' per salvarla come screenshot")
        print()
        
        # Salva se richiesto
        if save_path:
            save_format_lower = save_format.lower()
            
            if save_format_lower in ["png", "jpg", "jpeg"]:
                print(f"💾 Salvando screenshot come {save_format}...")
                plotter.screenshot(save_path)
                print(f"✅ Screenshot salvato: {save_path}")
            
            elif save_format_lower == "html":
                print(f"💾 Salvando come HTML interattivo...")
                # Salva HTML che può essere visualizzato nel browser
                html_content = plotter.to_html()
                with open(save_path, "w") as f:
                    f.write(html_content)
                print(f"✅ HTML salvato: {save_path}")
                print(f"   Apri nel browser per visualizzare il grafico interattivo")
            
            elif save_format_lower == "obj":
                print(f"💾 Salvando come OBJ (mesh geometry)...")
                mesh.save(save_path)
                print(f"✅ Mesh salvato: {save_path}")
            
            else:
                print(f"❌ Formato non supportato: {save_format}")
                print(f"   Formati disponibili: png, jpg, html, obj")
        
        # Mostra plot interattivo solo se richiesto
        if show_plot:
            plotter.show()
        else:
            print("⏭️  Plot non mostrato (server mode)")

        
    except FileNotFoundError:
        print(f"❌ Errore: File non trovato '{mesh_path}'")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Errore nella lettura del mesh: {str(e)}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Leggi e plotta file mesh in 3D",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Esempi:
  # Plot interattivo (locale)
  python plot_mesh.py tests/mock_vtu/cylinder_0.vtu
  
  # Salva come immagine (server)
  python plot_mesh.py mesh.vtu -o output.png
  python plot_mesh.py mesh.vtu -o output.jpg -f jpg
  
  # Salva come HTML interattivo (per visualizzare nel browser)
  python plot_mesh.py mesh.vtu -o plot.html -f html --no-show
  
  # Salva geometry come mesh OBJ
  python plot_mesh.py mesh.vtu -o mesh_copy.obj -f obj --no-show
  
  # Server mode: no interactive, salva output
  python plot_mesh.py mesh.vtu -o result.png --no-show --quiet
        """
    )
    
    parser.add_argument(
        "mesh_path",
        help="Path al file mesh da plottare"
    )
    
    parser.add_argument(
        "--no-edges",
        action="store_false",
        dest="show_edges",
        default=True,
        help="Non mostrare gli spigoli della mesh"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_false",
        dest="show_info",
        default=True,
        help="Non stampare informazioni sulla mesh"
    )
    
    parser.add_argument(
        "-o", "--output",
        dest="save_path",
        default=None,
        help="Path per salvare il plot (es. 'output.png' o 'output.html')"
    )
    
    parser.add_argument(
        "-f", "--format",
        dest="save_format",
        default="png",
        choices=["png", "jpg", "html", "obj"],
        help="Formato salvataggio (default: png)"
    )
    
    parser.add_argument(
        "--no-show",
        action="store_false",
        dest="show_plot",
        default=True,
        help="Non mostrare plot interattivo (server mode)"
    )
    
    args = parser.parse_args()
    
    plot_mesh(
        mesh_path=args.mesh_path,
        show_edges=args.show_edges,
        show_info=args.show_info,
        save_path=args.save_path,
        save_format=args.save_format,
        show_plot=args.show_plot
    )


if __name__ == "__main__":
    main()
